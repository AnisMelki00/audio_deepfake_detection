"""Scientific checks that catch SNR, metric-direction, and split leakage errors."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import numpy as np
import pytest
from audio import mix_snr, pad_waveform
from metrics import detection_metrics, equal_error_rate, select_validation_threshold
from prepare_data import stratified_sample
import random


@pytest.mark.parametrize('snr', [0, 10, 20])
def test_snr_uses_power_and_not_amplitude_ratio(snr):
    rng=np.random.default_rng(52)
    speech=rng.normal(0, .08, 32000).astype(np.float32)
    noise=rng.normal(0, .7, 32000).astype(np.float32)
    y, actual=mix_snr(speech, noise, snr)
    independent=10*np.log10(np.sum(speech.astype(float)**2)/np.sum((y-speech).astype(float)**2))
    assert abs(independent-snr)<.001
    assert abs(actual-snr)<.001
    assert len(pad_waveform(y))==64000


def test_silent_noise_is_rejected():
    with pytest.raises(ValueError):
        mix_snr(np.ones(10), np.zeros(10), 10)


def test_eer_direction_and_tied_scores():
    labels=[0,0,1,1]
    assert equal_error_rate(labels,[.1,.2,.8,.9])==0
    assert equal_error_rate(labels,[.9,.8,.2,.1])==1
    assert equal_error_rate(labels,[.5,.5,.5,.5])==.5


def test_fixed_threshold_is_used_for_test_metrics():
    metrics=detection_metrics([0,0,1,1],[.1,.2,.3,.4],.35)
    assert metrics['eer_percent']==0
    assert metrics['recall']==.5  # EER-optimal test threshold must not replace .35.
    assert metrics['fp']==0 and metrics['fn']==1


def test_validation_condition_balance_is_independent_of_noise_replication():
    labels=[0,1,0,1]
    scores=[.1,.8,.3,.6]
    conditions=['clean','clean','noise','noise']
    original=select_validation_threshold(labels,scores,conditions)
    repeated=select_validation_threshold(labels[:2]+labels[2:]*12,scores[:2]+scores[2:]*12,conditions[:2]+conditions[2:]*12)
    assert original==repeated


def test_sampling_balances_strata_without_replacement():
    rows=[dict(utterance_id=f'{a}_{s}_{i}',attack_id=a,speaker_id=s) for a in ['A01','A02'] for s in ['s1','s2'] for i in range(8)]
    picked=stratified_sample(rows,12,random.Random(42))
    assert len({r['utterance_id'] for r in picked})==12
    for attack in ['A01','A02']:
        assert sum(r['attack_id']==attack for r in picked)==6
