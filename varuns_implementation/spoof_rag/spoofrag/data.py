"""Manifests (which clip plays which role), audio loading and the cached detector features.

Uses ASVspoof 2019 LA and ASVspoof 5 (uncoded clips only). Every clip is cut to its first 4 s.
Speakers are split by a hash, so bank and test clips never share a speaker.
The detector's H, logit and pooled embedding are computed once per clip and cached.
"""
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from common import read_csv, save_json, stable_seed, write_csv
from detector import load_detector, normalize_and_pad

from .config import ROOT
from .models import frozen_features

LA = ROOT / 'data/raw/asvspoof2019_la/LA'
A5 = ROOT / 'data/raw/asvspoof5'
A5_PROT = ROOT / 'data/downloads/asvspoof5/protocols'
CROP = 64000   # 4 s at 16 kHz
_POOL = ThreadPoolExecutor(16)


# ---------------------------------------------------------------- corpus protocols

def speaker_half(salt, speaker):
    return stable_seed('spoof_rag_v1', salt, speaker) % 2 == 0


def la19_rows():
    rows = []
    for split, role in [('train', 'la_train'), ('dev', 'la_dev'), ('eval', 'la_eval')]:
        ext = 'trn' if split == 'train' else 'trl'
        protocol = LA / 'ASVspoof2019_LA_cm_protocols' / f'ASVspoof2019.LA.cm.{split}.{ext}.txt'
        for line in protocol.read_text().split('\n'):
            if not line.strip():
                continue
            spk, utt, _, attack, key = line.split()
            path = LA / f'ASVspoof2019_LA_{split}/flac/{utt}.flac'
            rows.append(dict(corpus='LA19', split=split, role=role, speaker_id=spk, utterance_id=utt, gender='',
                             attack_id='bonafide' if attack == '-' else attack, label=int(key == 'spoof'),
                             path=str(path.relative_to(ROOT))))
    return rows


def asv5_rows():
    rows = []
    folders = {'train': 'flac_T', 'dev': 'flac_D', 'eval': 'flac_E_eval'}
    files = {'train': 'ASVspoof5.train.tsv', 'dev': 'ASVspoof5.dev.track_1.tsv', 'eval': 'ASVspoof5.eval.track_1.tsv'}
    for split in ['train', 'dev', 'eval']:
        for line in (A5_PROT / files[split]).read_text().split('\n'):
            if not line.strip():
                continue
            f = line.split()
            if f[3] != '-':   # skip codec-processed clips
                continue
            path = A5 / folders[split] / f'{f[1]}.flac'
            if not path.exists():
                continue
            if split == 'train':
                role = 'r_bank'
            elif split == 'dev':
                role = 'r_bank' if speaker_half('dev', f[0]) else 'r_val'
            else:
                role = 't_support' if speaker_half('eval', f[0]) else 't_test'
            rows.append(dict(corpus='ASV5', split=split, role=role, speaker_id=f[0], utterance_id=f[1], gender=f[2],
                             attack_id=f[7], label=int(f[8] == 'spoof'), path=str(path.relative_to(ROOT))))
    return rows


# ---------------------------------------------------------------- manifests

# n random rows (all if fewer), kept in their original order
def _pick(rows, n, seed):
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(rows), min(n, len(rows)), replace=False)
    return [rows[i] for i in sorted(chosen)]


# up to `per` random rows of every attack
def _balanced(rows, per, seed, key='attack_id'):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    out = []
    for i, c in enumerate(sorted(groups)):
        out += _pick(groups[c], per, seed + i)
    return out


def _bona(rows):
    return [r for r in rows if r['attack_id'] == 'bonafide']


def _spoof(rows):
    return [r for r in rows if r['attack_id'] != 'bonafide']


# One manifest for both settings. Full scale keeps every clip, medium takes class-balanced subsets.
def build_manifest(scale, path):
    full = scale == 'full'
    a5, la = asv5_rows(), la19_rows()
    rows = []

    def add(rs, role):
        rows.extend(dict(r, rrole=role) for r in rs)

    # setting A: ASVspoof 5 train and dev
    a5_train = [r for r in a5 if r['role'] == 'r_bank' and r['split'] == 'train']
    add(a5_train if full else _balanced(a5_train, 2000, 0), 'a5_train')
    a5_val = [r for r in a5 if r['role'] == 'r_val']
    add(_pick(_bona(a5_val), 4000 if full else 1500, 300) + _balanced(_spoof(a5_val), 500 if full else 188, 310), 'a5_val')

    # setting B: ASVspoof 2019 LA train and dev
    la_train = [r for r in la if r['role'] == 'la_train']
    add(la_train if full else _balanced(la_train, 1800, 700), 'la19_train')
    la_dev = [r for r in la if r['role'] == 'la_dev']
    add(_pick(_bona(la_dev), 4000 if full else 1500, 800) + _balanced(_spoof(la_dev), 667 if full else 250, 810), 'la19_val')

    # support clips of the new attacks: first 5, next 95, the rest (at most 500 at medium scale)
    support = [r for r in a5 if r['role'] == 't_support']
    add(_bona(support) if full else _pick(_bona(support), 2000, 100), 'sup_bona')
    by_attack = defaultdict(list)
    for r in _spoof(support):
        by_attack[r['attack_id']].append(r)
    k5, k100, rest = [], [], []
    for i, a in enumerate(sorted(by_attack)):
        order = np.random.default_rng(200 + i).permutation(len(by_attack[a]))
        clips = [by_attack[a][j] for j in order]
        k5 += clips[:5]
        k100 += clips[5:100]
        rest += clips[100:] if full else clips[100:500]
    add(k5, 'sup_k5')
    add(k100, 'sup_k100x')
    add(rest, 'sup_kallx' if full else 'sup_k500x')

    # test clips of the new attacks, and LA19 eval for forgetting
    test = [r for r in a5 if r['role'] == 't_test']
    add(test if full else _pick(_bona(test), 4000, 400) + _balanced(_spoof(test), 750, 410), 'test')
    la_eval = [r for r in la if r['role'] == 'la_eval']
    add(la_eval if full else _pick(_bona(la_eval), 1000, 500) + _balanced(_spoof(la_eval), 308, 510), 'la_eval')
    write_csv(path, rows)


# ---------------------------------------------------------------- audio

# Returns (raw waveform zero-padded to 4 s, its length, detector input)
class Clips(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path = self.rows[i]['path']
        wave, rate = sf.read(ROOT / path, dtype='float32', frames=CROP)
        if rate != 16000 or wave.ndim != 1 or len(wave) < 400 or not np.all(np.isfinite(wave)):
            raise ValueError(path)
        raw = np.zeros(CROP, np.float32)
        raw[:len(wave)] = wave
        return torch.from_numpy(raw), len(wave), torch.from_numpy(normalize_and_pad(wave))


def loader(rows, batch_size=64, workers=10):
    return DataLoader(Clips(rows), batch_size=batch_size, num_workers=workers, pin_memory=True, prefetch_factor=4)


# Number of valid wav2vec2 frames for a given number of samples
def wav2vec_frames(lengths):
    n = lengths.clone()
    for kernel, stride in [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]:
        n = torch.div(n - kernel, stride, rounding_mode='floor') + 1
    return n.clamp_min(1)


# ---------------------------------------------------------------- data used by every experiment

class Data:
    """Clips, labels and cached detector features for one Setup.

    role     role of each clip in this setting (the other setting's train/val clips are 'unused')
    y, yt    labels (1 = spoof) as numpy array / cuda tensor
    spk      speaker codes, attc: attack codes
    H        cached hidden states [N, 199, 768] (memory-mapped)
    logit    detector logit, demb: detector embedding, z: logit standardised on the validation clips
    """

    def __init__(self, cfg):
        self.cfg = cfg
        path = cfg.cache / 'manifest.csv'
        if not path.exists():
            cfg.cache.mkdir(parents=True, exist_ok=True)
            build_manifest(cfg.scale, path)
        self.rows = read_csv(path)
        for r in self.rows:
            r['label'] = int(r['label'])

        # rename this setting's train/val to r_train/val
        own, other = ('a5', 'la19') if cfg.variant == 'a5' else ('la19', 'a5')
        rename = {f'{own}_train': 'r_train', f'{own}_val': 'val', f'{other}_train': 'unused', f'{other}_val': 'unused'}
        self.raw_role = np.array([r['rrole'] for r in self.rows])
        self.role = np.array([rename.get(r, r) for r in self.raw_role])
        self.used = np.flatnonzero(self.role != 'unused')

        self.att = np.array([r['attack_id'] for r in self.rows])
        self.y = np.array([r['label'] for r in self.rows])
        self.yt = torch.from_numpy(self.y).long().cuda()
        speakers = {s: i for i, s in enumerate(sorted({r['speaker_id'] for r in self.rows}))}
        self.spk = torch.tensor([speakers[r['speaker_id']] for r in self.rows]).cuda()
        attacks = {a: i for i, a in enumerate(sorted(set(self.att)))}
        self.attc = torch.tensor([attacks[a] for a in self.att]).cuda()

        self.H, self.frames, self.logit, self.demb = self._cache()
        v = self.idx('val')
        self.z = (self.logit - self.logit[v].mean()) / self.logit[v].std()

    def idx(self, *roles):
        return np.flatnonzero(np.isin(self.role, roles))

    # Cached H of clips idx as a float cuda tensor, in the order of idx
    def h(self, idx):
        order = np.argsort(idx)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        x = torch.from_numpy(self._gather(np.asarray(idx)[order])).cuda(non_blocking=True)
        return x[torch.from_numpy(inverse).cuda()].float()

    # Read rows s (sorted) of the cache in contiguous runs on 16 threads.
    # Random reads are very slow when the cache is larger than RAM.
    def _gather(self, s):
        out = np.empty((len(s),) + self.H.shape[1:], dtype=self.H.dtype)
        if len(s) == 0:
            return out
        cut = np.flatnonzero(np.diff(s) != 1) + 1
        starts = np.r_[0, cut]
        ends = np.r_[cut, len(s)]

        def read(k):
            a, b = starts[k], ends[k]
            out[a:b] = self.H[s[a]:s[a] + (b - a)]

        list(_POOL.map(read, range(len(starts))))
        return out

    def _cache(self):
        C = self.cfg.cache
        meta = C / 'cache.json'
        if not meta.exists():
            _build_cache(self.rows, C)
        info = json.loads(meta.read_text())
        assert info['ids'] == [r['utterance_id'] for r in self.rows]
        H = np.load(C / 'H.npy', mmap_mode='r')
        logit = np.load(C / 'logit.npy').astype(np.float64)
        return H, np.array(info['frames']), logit, np.load(C / 'demb.npy')


# Run the frozen detector once over every clip and cache H, logit and embedding.
# Resumable: H is written in place, the rest is saved to parts/<start>.npz every CKPT clips.
def _build_cache(rows, C, CKPT=8192):
    det = load_detector('cuda')[0].eval()
    N = len(rows)
    row_bytes = 199 * 768 * 2
    parts = C / 'parts'
    parts.mkdir(exist_ok=True)

    hp = C / 'H.npy'
    if not hp.exists():
        np.lib.format.open_memmap(hp, mode='w+', dtype=np.float16, shape=(N, 199, 768)).flush()
    header = hp.stat().st_size - N * row_bytes
    assert header > 0

    # resume after the last saved part
    off = 0
    for st in sorted(int(f.stem) for f in parts.glob('*.npz')):
        z = np.load(parts / f'{st}.npz')
        assert st == off
        off += len(z['logit'])

    t0 = time.monotonic()
    fd = os.open(hp, os.O_WRONLY)
    buf = dict(logit=[], demb=[], frames=[])
    start = off

    def flush_part():
        nonlocal start
        if not buf['logit']:
            return
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        np.savez(parts / f'{start}.npz', logit=np.concatenate(buf['logit']), demb=np.concatenate(buf['demb']),
                 frames=np.array(buf['frames']))
        start += sum(len(x) for x in buf['logit'])
        for v in buf.values():
            v.clear()
        print('cached', start, 'of', N, round(time.monotonic() - t0), 's', flush=True)

    with torch.no_grad():
        for _, n, wave in loader(rows[off:], 64):
            h = frozen_features(det, wave.cuda(non_blocking=True))
            w = det.attention(h).softmax(1)
            pooled = (w * h).sum(1)
            buf['logit'].append(det.classifier(pooled).squeeze(1).float().cpu().numpy())
            buf['demb'].append(pooled.half().cpu().numpy())
            buf['frames'] += wav2vec_frames(n).clamp_max(199).tolist()
            data = np.ascontiguousarray(h.half().cpu().numpy()).tobytes()
            os.pwrite(fd, data, header + off * row_bytes)
            off += len(h)
            if off - start >= CKPT:
                flush_part()
        flush_part()
    os.close(fd)
    del det
    torch.cuda.empty_cache()

    zs = [np.load(parts / f'{st}.npz') for st in sorted(int(f.stem) for f in parts.glob('*.npz'))]
    logit = np.concatenate([z['logit'] for z in zs])
    assert len(logit) == N
    np.save(C / 'logit.npy', logit)
    np.save(C / 'demb.npy', np.concatenate([z['demb'] for z in zs]))
    frames = np.concatenate([z['frames'] for z in zs]).tolist()
    save_json(C / 'cache.json', dict(ids=[r['utterance_id'] for r in rows], frames=frames, seconds=time.monotonic() - t0))
