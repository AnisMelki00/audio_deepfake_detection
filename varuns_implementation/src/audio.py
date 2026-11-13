"""Deterministic waveform preparation; SNR is measured before padding/normalization."""
from functools import lru_cache
import numpy as np
import soundfile as sf
from common import ROOT


@lru_cache(maxsize=4500)
def read_waveform(relative_path):
    waveform, rate = sf.read(ROOT / relative_path, dtype='float32')
    if rate != 16000 or waveform.ndim != 1 or not np.all(np.isfinite(waveform)):
        raise ValueError(f'Expected finite mono 16 kHz audio: {relative_path}')
    waveform.flags.writeable = False
    return waveform


def mix_snr(speech, noise, snr_db):
    speech, noise = np.asarray(speech, dtype=np.float64), np.asarray(noise, dtype=np.float64)
    if speech.shape != noise.shape or speech.ndim != 1 or speech.size == 0:
        raise ValueError('Speech and noise must have equal nonempty 1D shapes')
    px, pn = np.mean(speech**2), np.mean(noise**2)
    if not np.isfinite(px + pn) or min(px, pn) < 1e-12:
        raise ValueError('Cannot set SNR for silent or nonfinite speech/noise')
    alpha = np.sqrt(px / (pn * 10**(float(snr_db)/10)))
    mixture = (speech + alpha*noise).astype(np.float32)
    achieved = 10*np.log10(px / np.mean((mixture.astype(np.float64)-speech)**2))
    if abs(achieved-float(snr_db)) > 0.1:
        raise ValueError(f'SNR mismatch: requested {snr_db}, achieved {achieved}')
    return mixture, float(achieved)


def render_unpadded(row):
    waveform = read_waveform(row['speech_path'])
    start, length = int(row['crop_start']), int(row['crop_samples'])
    speech = waveform[start:start+length]
    if len(speech) != length:
        raise ValueError('Speech crop exceeds waveform')
    if row['condition'] == 'clean':
        return speech.copy(), None
    start = int(row['noise_start'])
    noise = read_waveform(row['noise_path'])[start:start+length]
    return mix_snr(speech, noise, float(row['snr_db']))


def pad_waveform(waveform, target=64000, policy='zero'):
    if len(waveform) > target:
        raise ValueError('Crop speech before padding')
    if policy == 'zero':
        return np.pad(waveform, (0, target-len(waveform))).astype(np.float32)
    if policy == 'repeat':
        return np.tile(waveform, int(np.ceil(target/len(waveform))))[:target].astype(np.float32)
    raise ValueError(f'Unsupported padding policy: {policy}')
