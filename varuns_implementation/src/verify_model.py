"""Audit strict loading, upstream parity, repeatability, and training readiness."""
import ast
import json
import time
import numpy as np
import torch
from torch import nn
from transformers import Wav2Vec2Model, Wav2Vec2Config
from common import ROOT, read_csv, save_json, sha256
from detector import load_detector, prepare_input
from download_model import MODEL_DIR, EXPECTED_SHA256


def main():
    torch.set_num_threads(8)
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU access unavailable; run verification on a CUDA-enabled host')
    device='cuda'
    rows=read_csv(ROOT/'data/manifests/validation_mixtures.csv')
    clean=[r for r in rows if r['condition']=='clean']
    probe=[next(r for r in clean if int(r['label'])==label) for label in [0,1]]
    wave=torch.tensor(np.stack([prepare_input(r)[0] for r in probe]),device=device)
    model,ckpt=load_detector(device)
    with torch.inference_mode():
        output=model(wave)
        repeat=model(wave)
    assert torch.isfinite(output).all() and output.shape==(2,)
    assert torch.equal(output,repeat), 'Nonrepeatable inference'
    # Evaluate the actual published class, isolated from unrelated app imports.
    source=MODEL_DIR/'upstream/backend/inference.py'
    tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='W2VClassifier')
    namespace={'torch':torch,'nn':nn,'Wav2Vec2Model':Wav2Vec2Model}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),'exec'),namespace)
    reference=namespace['W2VClassifier'](Wav2Vec2Model(Wav2Vec2Config(**ckpt['encoder_config'])))
    reference.load_state_dict(ckpt['model_state_dict'],strict=True)
    reference=reference.to(device).eval()
    with torch.inference_mode():
        upstream,_=reference(wave)
    difference=float((upstream-output).abs().max())
    assert difference<1e-5, f'Upstream parity failed: {difference}'
    del reference
    torch.cuda.empty_cache()
    # No optimizer step: verify that future fine-tuning can reach the intended blocks.
    for p in model.parameters(): p.requires_grad=False
    for block in model.encoder.encoder.layers[-4:]:
        for p in block.parameters(): p.requires_grad=True
    for module in (model.attention,model.classifier):
        for p in module.parameters(): p.requires_grad=True
    model.layer_logits.requires_grad=True
    loss=nn.functional.binary_cross_entropy_with_logits(model(wave),torch.tensor([0.,1.],device=device))
    loss.backward()
    head_norm=float(model.classifier[-1].weight.grad.norm())
    block_norm=float(model.encoder.encoder.layers[-1].feed_forward.output_dense.weight.grad.norm())
    assert head_norm>0 and block_norm>0 and np.isfinite(head_norm+block_norm)
    model.zero_grad(set_to_none=True)
    for p in model.parameters(): p.requires_grad=False
    torch.cuda.reset_peak_memory_stats()
    batch_rows=clean[:32]
    batch=torch.tensor(np.stack([prepare_input(r)[0] for r in batch_rows]),device=device)
    with torch.inference_mode():
        model(batch)
        torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(3): model(batch)
        torch.cuda.synchronize()
    seconds=(time.perf_counter()-start)/3
    metadata={k:ckpt.get(k) for k in ['model','pretrained','epoch','seed','dev_eer','threshold_logit','threshold_source','config','versions','prep_manifest_sha256']}
    audit=dict(selected_model='rudranshiverma/audio-deepfake-detection-model/wav2vec2_seed0.pt',
               checkpoint_sha256=EXPECTED_SHA256,strict_load=True,repeatable=True,
               upstream_max_abs_logit_error=difference,probe_utterances=[r['utterance_id'] for r in probe],
               probe_labels=[int(r['label']) for r in probe],probe_logits=output.cpu().tolist(),
               gradient_head_norm=head_norm,gradient_last_transformer_norm=block_norm,
               optimizer_steps=0,model_parameters=sum(p.numel() for p in model.parameters()),
               device=torch.cuda.get_device_name(),gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
               torch_version=str(torch.__version__),torch_cuda=torch.version.cuda,
               batch_size=32,seconds_per_batch=seconds,inputs_per_second=32/seconds,
               peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),checkpoint_metadata=metadata,
               source_training_split='ASVspoof 2019 LA train',source_selection_split='ASVspoof 2019 LA dev',
               source_augmentation='RawBoost algorithm 5 (convolutive plus impulsive signal-dependent noise)',
               historical_overlap_caveat='Published code excludes eval from gradient training; full historical data exposure cannot be independently guaranteed.',
               preprocessing='First 64000 samples; normalize valid samples by (x-mean)/sqrt(var+1e-7); right zero-padding.',
               noise_mixtures='Float32 additive mixtures before normalization; no clipping, quantization, or denoising.')
    save_json(ROOT/'reports/model_audit.json',audit)
    lines=['**Model verification**','',
           'Selected the AudioInsight Wav2Vec2 checkpoint. The initially proposed CAA checkpoint was rejected because its source repository returns 404.',
           '', 'Published training code uses LA train for gradient updates and LA dev for checkpoint selection. The model already used RawBoost augmentation; this is not an entirely clean-trained baseline. DEMAND exposure is not documented in that training code.',
           '', 'The source and weight revisions are pinned in data/provenance/model.json. The downloaded checkpoint matches the SHA-256 published in the source repository.',
           f'',f'Parameters: {audit["model_parameters"]:,}. Upstream output error: {difference:.8g}. Repeated evaluation was identical.',
           f'Both classifier and final transformer gradients were nonzero. Optimizer steps performed: 0.',
           f'GPU: {audit["device"]}. Batch 32 throughput: {32/seconds:.1f} inputs/second; peak allocated GPU memory: {audit["peak_gpu_memory_bytes"]/2**30:.2f} GiB.',
           '', 'The architecture uses learned layer weights, attention pooling, and a single spoof logit. Future fine-tuning should use binary cross-entropy with logits and preserve this head.',
           'The first four seconds are used to match upstream preprocessing; this replaces the provisional center crop in the initial plan.',
           'The checkpoint authors report development/evaluation metrics; those are not our measured project results. Historical data exposure cannot be proven absent solely from public code.', '']
    (ROOT/'reports/model_audit.md').write_text('\n'.join(lines))
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__': main()
