"""Wav2Vec2 detector matching the pinned AudioInsight checkpoint architecture.

Architecture reference: rudranshiverma/audioinsight-deepfake-audio-detection,
commit 6edf4d952edd5273ad0e1099b8fc99e7225680a1, backend/inference.py.
The public checkpoint uses 0=genuine, 1=spoof and one spoof logit.
"""
from common import ROOT, sha256
import numpy as np
import torch
from torch import nn
from transformers import Wav2Vec2Config, Wav2Vec2Model
from audio import pad_waveform, render_unpadded
from download_model import MODEL_DIR, EXPECTED_SHA256


class Detector(nn.Module):
    def __init__(self, encoder_config):
        super().__init__()
        cfg = {k: v for k, v in encoder_config.items() if k != 'transformers_version'}
        self.encoder = Wav2Vec2Model(Wav2Vec2Config(**cfg))
        dim = self.encoder.config.hidden_size
        self.layer_logits = nn.Parameter(torch.zeros(self.encoder.config.num_hidden_layers+1))
        self.attention = nn.Sequential(nn.Linear(dim,128),nn.Tanh(),nn.Linear(128,1))
        self.classifier = nn.Sequential(nn.Linear(dim,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,1))

    def embed(self, wave):
        hidden = self.encoder(wave, output_hidden_states=True).hidden_states
        with torch.autocast(wave.device.type, enabled=False):
            stacked = torch.stack([h.float() for h in hidden], dim=0)
            weights = self.layer_logits.softmax(dim=0)[:,None,None,None]
            mixed = (weights*stacked).sum(dim=0)
            attention = self.attention(mixed).softmax(dim=1)
            pooled = (attention*mixed).sum(dim=1)
        return pooled, attention.squeeze(-1)

    def forward(self, wave):
        pooled, _ = self.embed(wave)
        with torch.autocast(wave.device.type, enabled=False):
            return self.classifier(pooled).squeeze(1)


def normalize_and_pad(wave):
    """Normalize the valid first-four-second crop, THEN zero-pad, as upstream."""
    wave = np.asarray(wave, dtype=np.float32)
    normalized = (wave-wave.mean())/np.sqrt(wave.var()+1e-7)
    return pad_waveform(normalized, 64000, 'zero')


def prepare_input(row):
    wave, achieved = render_unpadded(row)
    return normalize_and_pad(wave), achieved


def load_detector(device='cpu'):
    path = MODEL_DIR / 'wav2vec2_seed0.pt'
    if sha256(path) != EXPECTED_SHA256:
        raise ValueError('Checkpoint differs from the audited upstream SHA-256')
    # torch.__version__ may be saved as this harmless string subclass.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['model'] != 'wav2vec2' or checkpoint['threshold_source'] != 'dev_eer':
        raise ValueError('Unexpected checkpoint identity/provenance')
    model = Detector(checkpoint['encoder_config'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.to(device).eval(), checkpoint
