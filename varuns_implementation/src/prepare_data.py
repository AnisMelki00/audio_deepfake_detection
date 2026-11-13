"""Create audited speech/noise partitions and deterministic mixture manifests."""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from common import ROOT, config, save_json, sha256, stable_seed, write_csv


def stratified_sample(rows, count, rng):
    """Round-robin attack/speaker strata; sample without replacement."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['attack_id'], row['speaker_id'])].append(row)
    if sum(map(len, groups.values())) < count:
        raise ValueError('Insufficient speech in the requested partition')
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        groups[key].sort(key=lambda r: r['utterance_id'])
        rng.shuffle(groups[key])
    chosen = []
    while len(chosen) < count:
        for key in keys:
            if groups[key]:
                chosen.append(groups[key].pop())
                if len(chosen) == count:
                    return chosen
    return chosen


def safe_extract(archive, member, destination):
    destination = Path(destination).resolve()
    target = (destination / member).resolve()
    if not target.is_relative_to(destination):
        raise ValueError(f'Unsafe archive path: {member}')
    if member.endswith('/'):
        target.mkdir(parents=True, exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as src, target.open('wb') as dst:
            shutil.copyfileobj(src, dst)
    return target


def speech_partitions(cfg):
    rng = random.Random(cfg['seed'])
    archive_path = ROOT / 'data/downloads/asvspoof2019_la/LA.zip'
    if not (ROOT / 'data/provenance/LA.zip.json').exists():
        raise RuntimeError('Step 1 must finish checksum verification before preparation')
    rows = {}
    official_counts = {}
    raw = ROOT / 'data/raw/asvspoof2019_la'
    with ZipFile(archive_path) as z:
        names = z.namelist()
        for split, suffix in [('train', 'train.trn.txt'), ('dev', 'dev.trl.txt'), ('eval', 'eval.trl.txt')]:
            matches = [n for n in names if 'cm_protocols/' in n and n.endswith(suffix) and '__MACOSX' not in n]
            if len(matches) != 1:
                raise RuntimeError(f'Expected one {split} CM protocol, found {matches}')
            path = safe_extract(z, matches[0], raw)
            parsed = []
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5 or fields[4] not in ('bonafide', 'spoof'):
                    raise ValueError(f'Unexpected countermeasure protocol row: {line}')
                speaker, utterance, _, attack, label = fields
                parsed.append(dict(utterance_id=utterance, official_split=split, speaker_id=speaker,
                                   attack_id=attack, label=int(label == 'spoof')))
            rows[split] = parsed
            official_counts[split] = dict(Counter('spoof' if r['label'] else 'genuine' for r in parsed))
        dev_speakers = sorted({r['speaker_id'] for r in rows['dev']})
        rng.shuffle(dev_speakers)
        speaker_cut = round(len(dev_speakers)*cfg['validation_speaker_fraction'])
        validation_speakers = set(dev_speakers[:speaker_cut])
        support_speakers = set(dev_speakers[speaker_cut:])
        pools = {'train': rows['train'], 'test': rows['eval'],
                 'validation': [r for r in rows['dev'] if r['speaker_id'] in validation_speakers],
                 'support': [r for r in rows['dev'] if r['speaker_id'] in support_speakers]}
        selected = []
        for split, count in cfg['speech_counts'].items():
            if count % 2:
                raise ValueError('Balanced split sizes must be even')
            for label in (0, 1):
                chosen = stratified_sample([r for r in pools[split] if r['label'] == label], count // 2, rng)
                selected.extend(dict(r, project_split=split) for r in chosen)
        audio_members = {Path(n).stem: n for n in names if n.endswith('.flac') and '__MACOSX' not in n}
        hashes = {}
        for i, row in enumerate(selected):
            path = safe_extract(z, audio_members[row['utterance_id']], raw)
            waveform, rate = sf.read(path, dtype='float32')
            if rate != cfg['sample_rate'] or waveform.ndim != 1 or len(waveform) < 400:
                raise ValueError(f'Unexpected audio format: {path}')
            if not np.all(np.isfinite(waveform)) or np.mean(waveform.astype(np.float64) ** 2) < 1e-12:
                raise ValueError(f'Invalid/silent speech: {path}')
            pcm_hash = hashlib.sha256(waveform.tobytes()).hexdigest()
            if pcm_hash in hashes and hashes[pcm_hash]['project_split'] != row['project_split']:
                raise ValueError(f'Identical decoded audio across partitions: {row}, {hashes[pcm_hash]}')
            hashes[pcm_hash] = row
            length = min(len(waveform), cfg['target_samples'])
            row.update(path=str(path.relative_to(ROOT)), sample_rate=rate, samples=len(waveform),
                       duration_seconds=len(waveform)/rate, sha256=sha256(path), pcm_sha256=pcm_hash,
                       crop_start=0 if cfg['crop_policy'] == 'first' else max(0, (len(waveform)-cfg['target_samples'])//2), crop_samples=length)
            if (i+1) % 500 == 0:
                print(f'Extracted and checked {i+1}/{len(selected)} speech files', flush=True)
    selected.sort(key=lambda r: (r['project_split'], r['utterance_id']))
    if len({r['utterance_id'] for r in selected}) != sum(cfg['speech_counts'].values()):
        raise ValueError('Duplicate speech IDs')
    partitions = {}
    for split in cfg['speech_counts']:
        part = [r for r in selected if r['project_split'] == split]
        partitions[split] = part
        write_csv(ROOT / f'data/manifests/{split}.csv', part)
    for a, pa in partitions.items():
        for b, pb in partitions.items():
            if a != b and {r['speaker_id'] for r in pa} & {r['speaker_id'] for r in pb}:
                raise ValueError(f'Speaker overlap between {a} and {b}')
    write_csv(ROOT / 'data/manifests/speech.csv', selected)
    return selected, official_counts


def noise_partitions(cfg):
    intervals = []
    raw = ROOT / 'data/raw/demand'
    for env in cfg['seen_environments'] + cfg['held_out_environments']:
        archive_path = ROOT / f'data/downloads/demand/{env}_16k.zip'
        if not (ROOT / f'data/provenance/{env}_16k.zip.json').exists():
            raise RuntimeError(f'Step 1 checksum verification not complete for {env}')
        with ZipFile(archive_path) as z:
            matches = [n for n in z.namelist() if Path(n).name == cfg['noise_channel'] and '__MACOSX' not in n]
            if len(matches) != 1:
                raise ValueError(f'Expected one channel {cfg["noise_channel"]}: {matches}')
            path = safe_extract(z, matches[0], raw / env)
        waveform, rate = sf.read(path, dtype='float32')
        if rate != cfg['sample_rate'] or waveform.ndim != 1 or not np.all(np.isfinite(waveform)):
            raise ValueError(f'Unexpected noise format: {path}')
        seen = env in cfg['seen_environments']
        regions = {'train': (0, .50), 'validation': (.52, .65), 'support': (.67, .80), 'test': (.82, 1)} if seen else {'support': (0, .40), 'test': (.44, 1)}
        previous_end = None
        for split, (lo, hi) in regions.items():
            start, end = int(lo * len(waveform)), int(hi * len(waveform))
            if end-start < cfg['target_samples']:
                raise ValueError('Noise interval is shorter than a speech crop')
            if previous_end is not None and start-previous_end < cfg['target_samples']:
                raise ValueError('Noise interval guard gap is shorter than one crop')
            previous_end = end
            intervals.append(dict(environment=env, recording_id=env, channel=cfg['noise_channel'],
                                  noise_group='seen' if seen else 'held_out', project_split=split,
                                  path=str(path.relative_to(ROOT)), sample_rate=rate,
                                  start_sample=start, end_sample=end, recording_samples=len(waveform),
                                  sha256=sha256(path)))
    write_csv(ROOT / 'data/manifests/noise_intervals.csv', intervals)
    return intervals


def mixture_manifests(speech, noise, cfg):
    counts = {}
    for split in ('validation', 'test'):
        mixtures = []
        environments = cfg['seen_environments'] + (cfg['held_out_environments'] if split == 'test' else [])
        intervals = {n['environment']: n for n in noise if n['project_split'] == split}
        for row in [s for s in speech if s['project_split'] == split]:
            base = dict(utterance_id=row['utterance_id'], speech_path=row['path'], label=row['label'],
                        project_split=split, crop_start=row['crop_start'], crop_samples=row['crop_samples'])
            mixtures.append(dict(base, condition='clean', environment='clean', noise_group='clean',
                                 snr_db='', noise_path='', noise_start='', noise_samples='', seed=cfg['seed']))
            for env in environments:
                interval = intervals[env]
                seed = stable_seed(cfg['seed'], split, row['utterance_id'], env)
                rng = random.Random(seed)
                start = rng.randint(interval['start_sample'], interval['end_sample']-row['crop_samples'])
                for snr in cfg['snr_db']:
                    mixtures.append(dict(base, condition=f'{env}_{snr}dB', environment=env,
                                         noise_group=interval['noise_group'], snr_db=snr, noise_path=interval['path'],
                                         noise_start=start, noise_samples=row['crop_samples'], seed=seed))
        write_csv(ROOT / f'data/manifests/{split}_mixtures.csv', mixtures)
        counts[split] = len(mixtures)
    return counts


def main():
    cfg = config()
    speech, official = speech_partitions(cfg)
    noise = noise_partitions(cfg)
    mixtures = mixture_manifests(speech, noise, cfg)
    summary = {}
    for split in cfg['speech_counts']:
        rows = [s for s in speech if s['project_split'] == split]
        summary[split] = dict(count=len(rows), labels=dict(Counter(str(s['label']) for s in rows)),
                              speakers=sorted({s['speaker_id'] for s in rows}),
                              attacks=dict(sorted(Counter(s['attack_id'] for s in rows).items())))
    audit = dict(seed=cfg['seed'], official_counts=official, project_splits=summary,
                 mixture_counts=mixtures, utterance_overlap=False, speaker_overlap=False,
                 decoded_duplicate_overlap=False, noise_intervals_overlap=False,
                 manifest_hashes={p.name: sha256(p) for p in sorted((ROOT/'data/manifests').glob('*.csv'))})
    save_json(ROOT / 'reports/data_audit.json', audit)
    lines = ['**Data preparation audit**', '', 'All selected audio decoded successfully at 16 kHz mono.', '',
             '| Partition | Genuine | Spoof | Speakers |', '| --- | ---: | ---: | ---: |']
    for split, r in summary.items():
        lines.append(f'| {split} | {r["labels"]["0"]} | {r["labels"]["1"]} | {len(r["speakers"])} |')
    lines += ['', 'Utterances, speakers, and identical decoded recordings are disjoint across project partitions.',
              'Noise intervals are separated by at least four seconds; one microphone channel is extracted per environment.',
              f'Validation inputs: {mixtures["validation"]}; test inputs: {mixtures["test"]}.',
              'All mixture crops and noise positions are fixed in the CSV manifests. Held-out noise never occurs in validation.',
              '', 'The complete source archives remain in data/downloads. Only selected speech and channel 01 of each noise recording are extracted.',
              'This is a balanced subset benchmark, not an estimate under the original corpus class prevalence.',
              'Detailed attack counts, speaker IDs, and file hashes are in data_audit.json and data/manifests/.', '']
    (ROOT / 'reports/data_audit.md').write_text('\n'.join(lines))
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
