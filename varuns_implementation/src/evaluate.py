"""Run/resume frozen baseline scoring, calibrate on validation, and report test metrics."""
from __future__ import annotations
import argparse
import csv
import json
import time
from collections import defaultdict

from common import ROOT, config, read_csv, save_json, sha256, write_csv
import numpy as np
import torch
from scipy.special import expit
from audio import render_unpadded
from detector import load_detector, prepare_input
from download_model import EXPECTED_SHA256
from metrics import detection_metrics, select_validation_threshold

RUN = ROOT/'runs/pretrained_baseline'


def score(model, split, batch_size, device):
    manifest=ROOT/f'data/manifests/{split}_mixtures.csv'
    rows=read_csv(manifest)
    if any(r['project_split']!=split for r in rows):
        raise ValueError('Manifest split identity mismatch')
    if split=='validation' and any(r['noise_group']=='held_out' for r in rows):
        raise ValueError('Held-out noise cannot enter validation')
    output=RUN/f'{split}_scores.csv'
    run_meta=RUN/f'{split}_scoring.json'
    identity=dict(manifest_sha256=sha256(manifest),checkpoint_sha256=EXPECTED_SHA256,
                  preprocessing_sha256=sha256(ROOT/'src/detector.py'),
                  audio_sha256=sha256(ROOT/'src/audio.py'),
                  input_count=len(rows),dtype='float32',batch_size=batch_size)
    if run_meta.exists():
        existing=json.loads(run_meta.read_text())
        if any(existing.get(k)!=v for k,v in identity.items()):
            raise RuntimeError('Inputs or scoring code changed; use a separate run directory')
    else:
        if output.exists(): raise RuntimeError('Score file exists without run metadata')
        save_json(run_meta,identity)
    done=read_csv(output) if output.exists() else []
    for before, expected in zip(done,rows):
        if any(before[k]!=str(expected[k]) for k in expected):
            raise RuntimeError('Existing score rows do not match the manifest prefix')
    if len(done)>len(rows): raise RuntimeError('Too many saved scores')
    fields=list(rows[0])+['spoof_logit','spoof_score','achieved_snr_db']
    started=time.monotonic()
    initial=len(done)
    last_update=started
    with output.open('a',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        if not done: writer.writeheader()
        for offset in range(initial,len(rows),batch_size):
            part=rows[offset:offset+batch_size]
            prepared=[prepare_input(r) for r in part]
            wave=torch.from_numpy(np.stack([p[0] for p in prepared])).to(device)
            with torch.inference_mode():
                logits=model(wave).cpu().numpy().astype(float)
            if not np.all(np.isfinite(logits)): raise ValueError('Nonfinite logits')
            for row,logit,(_,snr) in zip(part,logits,prepared):
                writer.writerow(dict(row,spoof_logit=float(logit),spoof_score=float(expit(logit)),
                                     achieved_snr_db='' if snr is None else snr))
            stream.flush()
            completed=offset+len(part)
            now=time.monotonic()
            if now-last_update>=20 or completed==len(rows):
                rate=(completed-initial)/max(now-started,.001)
                print(f'{split}: {completed}/{len(rows)} inputs, {rate:.1f}/s',flush=True)
                last_update=now
                save_json(RUN/'progress.json',dict(split=split,completed=completed,total=len(rows),inputs_per_second=rate))
    scored=read_csv(output)
    identity.update(completed=len(scored),scores_sha256=sha256(output),complete=True)
    save_json(run_meta,identity)
    return scored


def metrics_by_condition(rows,threshold):
    groups=defaultdict(list)
    for row in rows: groups[row['condition']].append(row)
    results=[]
    for name,group in sorted(groups.items()):
        first=group[0]
        metric=detection_metrics([int(r['label']) for r in group],
                                 [float(r['spoof_logit']) for r in group],threshold)
        results.append(dict(condition=name,environment=first['environment'],noise_group=first['noise_group'],
                            snr_db=first['snr_db'],**metric))
    return results


def figures(metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.signal import stft
    destination=ROOT/'reports/figures'
    destination.mkdir(parents=True,exist_ok=True)
    clean=next(r for r in metrics if r['condition']=='clean')
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True,layout='constrained')
    for ax,kind in zip(axes,['seen','held_out']):
        envs=sorted({r['environment'] for r in metrics if r['noise_group']==kind})
        for env in envs:
            values=sorted([r for r in metrics if r['environment']==env],key=lambda r:float(r['snr_db']))
            ax.plot([float(r['snr_db']) for r in values],[r['eer_percent'] for r in values],marker='o',label=env)
        ax.axhline(clean['eer_percent'],color='black',linestyle='--',linewidth=1,label='Clean speech')
        ax.set(title='Seen environments' if kind=='seen' else 'Held-out environments',xlabel='SNR (dB)',xticks=[0,10,20])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Equal error rate (%)')
    fig.suptitle('Frozen Wav2Vec2 baseline · 600 fixed test utterances per condition')
    fig.savefig(destination/'baseline_eer_by_snr.png',dpi=180)
    fig.savefig(destination/'baseline_eer_by_snr.pdf')
    plt.close(fig)
    rows=read_csv(ROOT/'data/manifests/validation_mixtures.csv')
    uid=next(r['utterance_id'] for r in rows if r['condition']=='clean' and r['label']=='0')
    example=[next(r for r in rows if r['utterance_id']==uid and r['condition']==c)
             for c in ['clean','DKITCHEN_20dB','DKITCHEN_10dB','DKITCHEN_0dB']]
    fig,axes=plt.subplots(2,4,figsize=(13,5),layout='constrained')
    for col,row in enumerate(example):
        wave,actual=render_unpadded(row)
        axes[0,col].plot(np.arange(len(wave))/16000,wave,lw=.4)
        axes[0,col].set(title=row['condition'],xlabel='Time (s)')
        f,t,z=stft(wave,fs=16000,nperseg=512,noverlap=384)
        axes[1,col].pcolormesh(t,f/1000,20*np.log10(np.maximum(abs(z),1e-6)),shading='auto',vmin=-100,vmax=-20,cmap='magma')
        axes[1,col].set(xlabel='Time (s)',ylim=(0,8))
    axes[0,0].set_ylabel('Amplitude')
    axes[1,0].set_ylabel('Frequency (kHz)')
    fig.suptitle(f'Validation genuine speech {uid}: controlled additive noise, before normalization')
    fig.savefig(destination/'noise_examples.png',dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if not (ROOT/'reports/model_audit.json').exists():
        raise RuntimeError('Complete model verification before baseline evaluation')
    torch.set_num_threads(8)
    torch.manual_seed(42)
    RUN.mkdir(parents=True,exist_ok=True)
    model,_=load_detector(args.device)
    for p in model.parameters(): p.requires_grad=False
    validation=score(model,'validation',args.batch_size,args.device)
    threshold,f1=select_validation_threshold([int(r['label']) for r in validation],
                                             [float(r['spoof_logit']) for r in validation],
                                             [r['condition'] for r in validation],tie_reference=0.0)
    calibration=dict(threshold_logit=threshold,threshold_sigmoid=float(expit(threshold)),weighted_validation_f1=f1,
                     fitted_on='validation_only',clean_total_weight=.5,seen_noise_total_weight=.5,
                     tie_rule='nearest zero logit, then lower threshold',
                     scores_sha256=sha256(RUN/'validation_scores.csv'),held_out_noise_used=False)
    save_json(RUN/'threshold.json',calibration)
    write_csv(RUN/'validation_metrics.csv',metrics_by_condition(validation,threshold))
    # This boundary deliberately occurs after all calibration choices are saved.
    test=score(model,'test',args.batch_size,args.device)
    results=metrics_by_condition(test,threshold)
    write_csv(ROOT/'reports/baseline_metrics.csv',results)
    write_csv(RUN/'test_metrics.csv',results)
    aggregates={}
    for kind in ['clean','seen','held_out']:
        group=[r for r in results if r['noise_group']==kind]
        aggregates[kind]={key:float(np.mean([r[key] for r in group])) for key in ['eer_percent','f1','recall']}
    summary=dict(status='complete',optimizer_steps=0,validation_inputs=len(validation),test_inputs=len(test),
                 test_utterances=len({r['utterance_id'] for r in test}),test_conditions=len(results),
                 calibration=calibration,macro_average_by_noise_group=aggregates,
                 checkpoint_sha256=EXPECTED_SHA256,config_sha256=sha256(ROOT/'configs/experiment.yaml'))
    save_json(ROOT/'reports/baseline_summary.json',summary)
    figures(results)
    lines=['**Frozen pretrained baseline results**','',
           f'Evaluated {len(test):,} inputs from 600 distinct test utterances in 19 conditions. No optimizer updates were performed.',
           f'The fixed spoof-logit threshold is {threshold:.8g}, selected exclusively from {len(validation):,} validation inputs.',
           'Clean and seen-noise validation examples each received half the total calibration weight.',
           '', '| Test condition | EER (%) | F1 | Spoof recall |', '| --- | ---: | ---: | ---: |']
    for r in results:
        lines.append(f'| {r["condition"]} | {r["eer_percent"]:.3f} | {r["f1"]:.4f} | {r["recall"]:.4f} |')
    lines += ['', 'Each row contains 300 genuine and 300 spoof utterances. EER uses the continuous logit ranking; its crossing threshold is not used for F1/recall.',
              'Seen/held-out summaries are macro-averages over conditions, not independent additional speech samples.',
              'The starting detector already received RawBoost augmentation. Held-out means excluded from this project’s training and validation noise assignments.',
              'This 600-utterance balanced subset is not the full official evaluation benchmark. Results cover two held-out noise environments and have limited precision.',
              '', 'See baseline_metrics.csv for precision, accuracy, confusion counts, and the fixed threshold.',
              'Per-example logits, sigmoid scores, mixture metadata, and calibration provenance are saved in runs/pretrained_baseline/.',
              'Figures: figures/baseline_eer_by_snr.png, figures/baseline_eer_by_snr.pdf, and figures/noise_examples.png.', '']
    (ROOT/'reports/baseline_results.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
