"""Retrieval with a stronger detector (XLS-R + LoRA) and with noisy input.

The detector, its training recipe and the bank/test split come from Anis Melki's scripts on the main branch.
The original checkpoint is not available, so the detector is retrained here with the same recipe.
"""
import json
import random
import time
import zlib

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForAudioClassification, get_linear_schedule_with_warmup

from detector import load_detector

from .config import RESULTS, ROOT, Setup
from .models import LoRALinear, classify_features, frozen_features
from .retrieval import eer, fused, select_lambda

LA = ROOT / 'data/raw/asvspoof2019_la/LA'
A5_EVAL = ROOT / 'data/raw/asvspoof5/flac_E_eval'
ESC = ROOT / 'data/raw/esc50/audio16k'
ESC_META = ROOT / 'data/provenance/esc50/esc50.csv'
RUNS = ROOT / 'runs/spoof_rag/noisy'
OUT = RESULTS / 'noisy'

XLSR = 'facebook/wav2vec2-xls-r-300m'
XLSR_REVISION = '1a640f32ac3e39899438a2931f9924c02f080a54'
CROP = 64000   # 4 s at 16 kHz
SNRS = [0, 5, 10, 15, 20]
SEEDS = [1234, 1235, 1236]   # 1234 is the seed of the original run
KS = [3, 7, 11, 31, 51]
ATTACKS = [f'A{i}' for i in range(17, 33)]


# ---------------------------------------------------------------- data splits

# ASVspoof 2019 LA split for training the detector (same rules and seed as make_asvspoof_splits.py)
def la19_split():
    parts = {}
    for part, ext in [('train', 'trn'), ('dev', 'trl'), ('eval', 'trl')]:
        path = LA / 'ASVspoof2019_LA_cm_protocols' / f'ASVspoof2019.LA.cm.{part}.{ext}.txt'
        df = pd.read_csv(path, sep=r'\s+', header=None, names=['speaker', 'utt', '_', 'attack', 'key'])
        df['path'] = [str(LA / f'ASVspoof2019_LA_{part}/flac/{u}.flac') for u in df.utt]
        df['label'] = (df.key == 'spoof').astype(int)
        parts[part] = df

    # eval speakers: 30% for dev, 70% for test
    ev = parts['eval']
    speakers = np.random.default_rng(42).permutation(sorted(ev.speaker.unique())).tolist()
    n_dev = int(round(0.3 * len(speakers)))
    bona = ev.label == 0
    dev_eval = ev[ev.speaker.isin(speakers[:n_dev]) & (bona | ev.attack.isin(['A07', 'A13', 'A17']))]
    known = ['A16', 'A19']   # same systems as A04 and A06 in the training set
    unknown = ['A08', 'A09', 'A10', 'A11', 'A12', 'A14', 'A15', 'A18']
    test = ev[ev.speaker.isin(speakers[n_dev:]) & (bona | ev.attack.isin(known + unknown))]

    def cap(df, n):
        spoof = df[df.label == 1].sample(frac=1, random_state=42).groupby('attack').head(n)
        return pd.concat([df[df.label == 0], spoof]).reset_index(drop=True)

    dev = cap(pd.concat([parts['dev'], dev_eval]), 500)
    dev['unseen'] = dev.attack.isin(['A07', 'A13', 'A17'])
    test = cap(test, 1000)
    test['unseen'] = test.attack.isin(unknown)

    # training set: all bona fide and 1,000 spoofs per attack
    train = parts['train']
    rng = random.Random(1234)
    keep = train.index[train.label == 0].tolist()
    for attack in sorted(train.attack[train.label == 1].unique()):
        keep += rng.sample(train.index[train.attack == attack].tolist(), 1000)
    return train.loc[keep].reset_index(drop=True), dev, test


# ESC-50 split (same rules and seed as make_noise_split.py).
# 25 noise classes are used for training. Test 'known' = the same classes, other recordings.
# Test 'unknown' = 15 classes that never appear in training or dev.
def noise_split():
    meta = pd.read_csv(ESC_META)
    rng = np.random.default_rng(42)
    known, dev_unknown, test_unknown = [], [], []
    for g in range(5):
        classes = rng.permutation(np.arange(g * 10, g * 10 + 10)).tolist()
        known += classes[:5]
        dev_unknown += classes[5:7]
        test_unknown += classes[7:]
    is_known = meta.target.isin(known)
    split = {
        'train': meta[is_known & meta.fold.isin([1, 2, 3])].assign(type='known'),
        'dev': pd.concat([meta[is_known & (meta.fold == 4)].assign(type='known'),
                          meta[meta.target.isin(dev_unknown)].assign(type='unknown')]),
        'test': pd.concat([meta[is_known & (meta.fold == 5)].assign(type='known'),
                           meta[meta.target.isin(test_unknown)].assign(type='unknown')]),
    }
    # a source recording may only be used in one split
    for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
        split[a] = split[a][~split[a].src_file.isin(split[b].src_file)]
    # a few silent clips are missing from the 16 kHz copy
    return {k: d[[(ESC / f).exists() for f in d.filename]].reset_index(drop=True) for k, d in split.items()}


def bank_and_test():
    return pd.read_csv(OUT / 'splits/bank.csv'), pd.read_csv(OUT / 'splits/test.csv')


# ---------------------------------------------------------------- audio and noise

def read_clip(path):
    wave, rate = sf.read(path, dtype='float32')
    assert rate == 16000 and wave.ndim == 1, path
    return wave


# Exactly n samples: crop (at random if rng is given), or repeat a clip that is too short
def fit_length(x, n, rng=None):
    if len(x) >= n:
        start = rng.randint(0, len(x) - n) if rng else 0
        return x[start:start + n]
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


def mix(speech, noise, snr):
    scale = np.sqrt(np.mean(speech ** 2) / (np.mean(noise ** 2) * 10 ** (snr / 10)))
    mixed = speech + scale * noise
    peak = np.abs(mixed).max()
    if peak > 0.99:   # avoid clipping, the SNR stays the same
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


class Noise:
    def __init__(self, files):
        self.clips = [read_clip(ESC / f) for f in files]

    # Random noise segment of length n, avoiding silent segments
    def draw(self, n, rng):
        for _ in range(50):
            x = fit_length(self.clips[rng.randrange(len(self.clips))], n, rng)
            if np.mean(x ** 2) > 1e-6:
                return x
        raise ValueError('only silent noise found')


# Random generator that is always the same for the same text
def fixed_rng(text):
    return random.Random(1234 + zlib.crc32(text.encode()))


# ---------------------------------------------------------------- detector

# XLS-R 300M with LoRA (r = 4, alpha = 4) on attention and feed-forward layers.
# The adapters, the layer weights and the classification head are trained.
class XlsrDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = AutoModelForAudioClassification.from_pretrained(XLSR, revision=XLSR_REVISION, num_labels=2,
                                                                   use_weighted_layer_sum=True)
        # from_pretrained leaves these weights uninitialised, so start from a plain average of the layers
        nn.init.constant_(self.net.layer_weights, 1 / len(self.net.layer_weights))
        self.net.config.layerdrop = 0.
        self.net.wav2vec2.config.layerdrop = 0.
        self.net.wav2vec2.requires_grad_(False)
        for layer in self.net.wav2vec2.encoder.layers:
            for name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']:
                setattr(layer.attention, name, LoRALinear(getattr(layer.attention, name), 4, 4, 0.1))
            for name in ['intermediate_dense', 'output_dense']:
                setattr(layer.feed_forward, name, LoRALinear(getattr(layer.feed_forward, name), 4, 4, 0.1))

    def forward(self, x, hidden=False):
        mean = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + 1e-7)
        out = self.net(input_values=x, output_hidden_states=hidden)
        return (out.logits, out.hidden_states) if hidden else out.logits

    def trained_weights(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {n: t.cpu() for n, t in self.state_dict().items() if n in names}


# ---------------------------------------------------------------- detector training

class TrainClips(Dataset):
    def __init__(self, df, noise):
        self.df = df
        self.noise = noise

    def __len__(self):
        return len(self.df)

    # random 4 s crop; with noise training, 80% of the clips get noise at 0-20 dB
    def __getitem__(self, i):
        x = fit_length(read_clip(self.df.path[i]), CROP, random)
        if self.noise is not None and random.random() <= 0.8:
            x = mix(x, self.noise.draw(CROP, random), random.uniform(0, 20))
        return torch.from_numpy(x.copy()), int(self.df.label[i])


# One of three conditions: clean, known noise or unknown noise. Each clip always gets the same noise and SNR.
class EvalClips(Dataset):
    def __init__(self, df, noise=None):
        self.df = df
        self.noise = noise

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        x = fit_length(read_clip(self.df.path[i]), CROP)
        if self.noise is not None:
            utt = self.df.utt[i]
            snr = SNRS[zlib.crc32(f'{utt}|snr'.encode()) % len(SNRS)]
            x = mix(x, self.noise.draw(CROP, fixed_rng(utt)), snr)
        return torch.from_numpy(x.copy()), int(self.df.label[i])


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def score(model, dataset):
    model.eval()
    out = []
    for x, _ in DataLoader(dataset, batch_size=64, num_workers=6, pin_memory=True):
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(x.cuda(non_blocking=True)).float()
        out.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    return np.concatenate(out)


# EER (%) for each condition, over all attacks and over unseen attacks only
def score_conditions(model, df, noises):
    rows = {}
    for cond, noise in noises.items():
        s = score(model, EvalClips(df, noise))
        unseen = ((df.label == 0) | df.unseen).to_numpy()
        rows[cond] = dict(all=eer(df.label, s), unseen=eer(df.label[unseen], s[unseen]))
    return rows


def eval_noises(split):
    d = noise_split()[split]
    return {'clean': None, 'known': Noise(d.filename[d.type == 'known']), 'unknown': Noise(d.filename[d.type == 'unknown'])}


# Train the detector. noisy=False is the same run without noise augmentation.
# The epoch with the lowest dev EER on unseen attacks (mean of the three conditions) is kept.
def train_detector(noisy, seed, epochs=20, patience=3):
    name = f"{'noise' if noisy else 'clean'}_s{seed}"
    run = RUNS / name
    if (run / 'info.json').exists():
        return
    run.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train, dev, test = la19_split()
    noise = Noise(noise_split()['train'].filename) if noisy else None
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TrainClips(train, noise), batch_size=8, shuffle=True, drop_last=True, num_workers=6,
                        pin_memory=True, worker_init_fn=seed_worker, generator=generator)
    dev_noises = eval_noises('dev')

    model = XlsrDetector().cuda()
    groups = {'lora': [], 'layer_weights': [], 'head': []}
    for n, p in model.named_parameters():
        if p.requires_grad:
            groups['lora' if 'lora_' in n else 'layer_weights' if 'layer_weights' in n else 'head'].append(p)
    opt = torch.optim.AdamW([
        {'params': groups['lora'], 'lr': 3e-4, 'weight_decay': 0.01},
        {'params': groups['head'], 'lr': 1e-3, 'weight_decay': 0.01},
        {'params': groups['layer_weights'], 'lr': 1e-2, 'weight_decay': 0.},
    ], fused=True)
    steps = epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler('cuda')
    counts = np.bincount(train.label)
    class_weights = torch.tensor(len(train) / (2 * counts), dtype=torch.float32).cuda()

    best, stale, history = np.inf, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        model.train()
        total = 0.
        for x, y in loader:
            with torch.autocast('cuda', dtype=torch.float16):
                logits = model(x.cuda(non_blocking=True))
            loss = nn.functional.cross_entropy(logits.float(), y.cuda(), weight=class_weights)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:   # skipped steps don't advance the schedule
                sched.step()
            total += loss.item()
        dev_eer = score_conditions(model, dev, dev_noises)
        torch.cuda.empty_cache()
        value = np.mean([r['unseen'] for r in dev_eer.values()])
        history.append(dict(epoch=ep, loss=total / len(loader), dev=dev_eer, dev_unseen=value, seconds=time.monotonic() - t0))
        print(name, json.dumps(history[-1]), flush=True)
        if value < best:
            best, stale = value, 0
            torch.save(model.trained_weights(), run / 'best.pt')
        else:
            stale += 1
        if stale >= patience:
            break

    model.load_state_dict(torch.load(run / 'best.pt', weights_only=True), strict=False)
    la19 = score_conditions(model, test, eval_noises('test'))
    params = {k: sum(p.numel() for p in ps) for k, ps in groups.items()}
    info = dict(noisy=noisy, seed=seed, params=params, best_dev_unseen=best, history=history, la19_test=la19,
                n_train=len(train), n_dev=len(dev), n_test=len(test))
    (run / 'info.json').write_text(json.dumps(info, indent=1))
    print(name, 'LA19 test', json.dumps(la19), flush=True)


# ---------------------------------------------------------------- embeddings of the bank and test clips

# Every version of a clip that we need: clean, plus noise at each SNR for test clips.
# Bank noise comes from the training noise files, so it never shares a recording with the test noise.
def versions(role):
    if role == 'bank':
        return ['clean', 'noisy']
    return ['clean'] + [f'{t}_{snr}' for t in ['known', 'unknown'] for snr in SNRS]


class Versions(Dataset):
    def __init__(self, df, role):
        self.files = df.file.tolist()
        self.role = role
        split = noise_split()
        if role == 'bank':
            self.noise = {'noisy': Noise(split['train'].filename)}
        else:
            t = split['test']
            self.noise = {k: Noise(t.filename[t.type == k]) for k in ['known', 'unknown']}

    def __len__(self):
        return len(self.files)

    # Returns all versions of clip i (zero-padded) and the number of real samples.
    # A test clip gets the same noise segment at every SNR.
    def __getitem__(self, i):
        f = self.files[i]
        x = read_clip(A5_EVAL / f'{f}.flac')[:CROP]
        out = [x]
        for kind, noise in self.noise.items():
            rng = fixed_rng(f'{f}|{kind}')
            segment = noise.draw(len(x), rng)
            for snr in ([rng.uniform(0, 20)] if self.role == 'bank' else SNRS):
                out.append(mix(x, segment, snr))
        padded = np.zeros((len(out), CROP), np.float32)
        padded[:, :len(x)] = np.stack(out)
        return torch.from_numpy(padded), len(x)


# Repeat short clips to 4 s, as in the training of the XLS-R detector
def repeat_pad(x, lengths):
    x = x.clone()
    for i, n in enumerate(lengths.tolist()):
        if n < CROP:
            x[i] = x[i, :n].repeat(CROP // n + 1)[:CROP]
    return x


# Normalise the real samples and keep zero padding, as in the training of the AudioInsight detector
def normalise_valid(x, lengths):
    mask = torch.arange(CROP, device=x.device)[None] < lengths[:, None]
    n = lengths[:, None].float()
    mean = (x * mask).sum(1, keepdim=True) / n
    var = ((x - mean).square() * mask).sum(1, keepdim=True) / n
    return (x - mean) / torch.sqrt(var + 1e-7) * mask


def load_model(name):
    if name == 'audioinsight':
        return load_detector('cuda')[0].eval()
    model = XlsrDetector()
    weights = torch.load(RUNS / name / 'best.pt', weights_only=True)
    missing = model.load_state_dict(weights, strict=False)
    assert not missing.unexpected_keys
    return model.cuda().eval()


# Returns (scores, embeddings). XLS-R: time average of hidden states `layers`. AudioInsight: its pooled vector.
def run_batch(name, model, x, lengths, layers):
    if name == 'audioinsight':
        h = frozen_features(model, normalise_valid(x, lengths))
        w = model.attention(h).softmax(1)
        return classify_features(model, h), (w * h).sum(1)[:, None]
    logits, states = model(repeat_pad(x, lengths), hidden=True)
    emb = torch.stack([states[i].float().mean(1) for i in layers], 1)
    return logits[:, 1] - logits[:, 0], emb


# Scores [versions, N] and embeddings [versions, N, layers, dim] for the bank or the test clips
@torch.no_grad()
def embed(name, role, layers):
    path = RUNS / 'embeddings' / f'{name}_{role}.npz'
    if path.exists():
        z = np.load(path)
        if z['layers'].tolist() == list(layers):
            return z['scores'], z['emb']
    df = bank_and_test()[role == 'test']
    model = load_model(name)
    scores, embs = [], []
    for x, n in DataLoader(Versions(df, role), batch_size=16, num_workers=12, pin_memory=True):
        b, v, _ = x.shape
        x = x.cuda(non_blocking=True).reshape(b * v, CROP)
        n = n.cuda().repeat_interleave(v)
        # small chunks, larger ones don't fit next to other jobs on the GPU
        with torch.autocast('cuda', dtype=torch.float16):
            parts = [run_batch(name, model, xx, nn, layers) for xx, nn in zip(x.split(48), n.split(48))]
        s, e = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        scores.append(s.float().reshape(b, v).cpu().numpy())
        embs.append(e.reshape(b, v, *e.shape[1:]).half().cpu().numpy())
    scores = np.concatenate(scores).T
    emb = np.concatenate(embs).swapaxes(0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, scores=scores, emb=emb, layers=np.array(layers))
    return scores, emb


# ---------------------------------------------------------------- retrieval

def unit(x):
    x = torch.from_numpy(x.astype(np.float32)).cuda()
    return x / x.norm(dim=1, keepdim=True)


# Log-odds of the similarity-weighted vote of the 10 nearest clips (same rule as in the main experiments)
def vote(sim, labels, k=10, tau=.1):
    s, j = sim.topk(k, 1)
    p = (torch.softmax(s / tau, 1) * labels[j].float()).sum(1).clamp(.01, .99)
    return torch.log(p / (1 - p)).cpu().numpy()


# Mean similarity to the k nearest spoofs minus the k nearest bona fide clips (rule of the original experiment)
def margin(sim, labels, k):
    spoof = sim[:, labels == 1].topk(k, 1).values.mean(1)
    bona = sim[:, labels == 0].topk(k, 1).values.mean(1)
    return (spoof - bona).cpu().numpy()


# Similarities within the bank, with clips of the same speaker removed
def leave_speaker_out(keys, speakers):
    sim = keys @ keys.T
    codes = torch.from_numpy(pd.factorize(speakers)[0]).cuda()
    sim[codes[:, None] == codes[None]] = -torch.inf
    return sim


# Hidden state and k with the lowest EER on the clean bank (leave-one-speaker-out, margin rule)
def select_layer(emb, bank):
    labels = torch.from_numpy(bank.label.to_numpy()).cuda()
    rows = []
    for layer in range(emb.shape[1]):
        sim = leave_speaker_out(unit(emb[:, layer]), bank.speaker)
        for k in KS:
            rows.append(dict(layer=layer, k=k, eer=eer(bank.label, margin(sim, labels, k))))
    best = min(rows, key=lambda r: (round(r['eer'], 6), r['layer'], r['k']))
    return best['layer'], best['k'], rows


# ---------------------------------------------------------------- evaluation

# Which versions of the bank clips are in the bank (indices into versions('bank'))
BANKS = {'clean': [0], 'noisy': [1], 'both': [0, 1]}


# Unit keys. The AudioInsight embedding is first standardised with its LA19 training clips, as in the main experiments.
def make_keys(name, emb):
    if name == 'audioinsight':
        cache = Setup('full', 'la19').cache
        roles = pd.read_csv(cache / 'manifest.csv', usecols=['rrole'], low_memory=False).rrole.to_numpy()
        train = np.load(cache / 'demb.npy', mmap_mode='r')[np.flatnonzero(roles == 'la19_train')].astype(np.float32)
        emb = (emb - train.mean(0)) / (train.std(0) + 1e-6)
    return unit(emb)


# Fusion weight picked on the bank itself, leaving out the clips of the query's speaker
def bank_lambda(z, keys, labels, speakers):
    lo = vote(leave_speaker_out(keys, speakers), labels)
    return select_lambda(labels.cpu().numpy(), z, lo)[0]


# Fused test scores for one bank. test_keys and test_z have one entry per test version.
def fuse_bank(z, keys, labels, speakers, test_z, test_keys):
    lam = bank_lambda(z, keys, labels, speakers)
    return lam, np.stack([fused(tz, vote(tk @ keys.T, labels), lam) for tz, tk in zip(test_z, test_keys)])


# Evaluate one detector with and without retrieval on every test version.
# Writes the scores to runs/ and one table per detector to results/noisy/.
def evaluate(name, draws=5):
    path = OUT / 'eer' / f'{name}.csv'
    if path.exists() and (RUNS / 'scores' / f'{name}.npz').exists():
        return
    bank, test = bank_and_test()
    y = test.label.to_numpy()
    bank_y = torch.from_numpy(bank.label.to_numpy()).cuda()
    n_layers = 1 if name == 'audioinsight' else 25

    # layer and k are picked on the clean bank
    bank_scores, bank_emb = embed(name, 'bank', range(n_layers))
    layer, k, grid = select_layer(bank_emb[0], bank)
    layers = [0] if n_layers == 1 else sorted({layer, 21})
    test_scores, test_emb = embed(name, 'test', layers)

    mean, std = bank_scores[0].mean(), bank_scores[0].std()
    bank_z = (bank_scores - mean) / std
    test_z = (test_scores - mean) / std
    names = versions('test')
    rows, saved = [], {'detector': test_scores}

    def add(system, bank_name, scores, **info):
        saved[f'{system}_{bank_name}' if bank_name else system] = scores
        for version, s in zip(names, scores):
            per_attack = [eer(y[keep], s[keep]) for keep in [(y == 0) | (test.attack == a) for a in ATTACKS]]
            rows.append(dict(model=name, system=system, bank=bank_name, test=version, eer=eer(y, s),
                             attack_mean=np.mean(per_attack), **info, **dict(zip(ATTACKS, per_attack))))

    add('detector', '', test_scores)
    bank_keys = [make_keys(name, e[:, layer]) for e in bank_emb]
    test_keys = [make_keys(name, e[:, layers.index(layer)]) for e in test_emb]
    for b, parts in BANKS.items():
        keys = torch.cat([bank_keys[i] for i in parts])
        z = np.concatenate([bank_z[i] for i in parts])
        labels = bank_y.repeat(len(parts))
        speakers = np.tile(bank.speaker, len(parts))
        lam, scores = fuse_bank(z, keys, labels, speakers, test_z, test_keys)
        add('fused', b, scores, lam=lam, layer=layer, k=10)
        kk = k * len(parts)
        add('margin', b, np.stack([margin(t @ keys.T, labels, kk) for t in test_keys]), layer=layer, k=kk)

    # hidden state 21 and k = 31, the choice of the original experiment
    if n_layers > 1:
        keys = make_keys(name, bank_emb[0][:, 21])
        original = [margin(make_keys(name, e[:, layers.index(21)]) @ keys.T, bank_y, 31) for e in test_emb]
        add('margin21', 'clean', np.stack(original), layer=21, k=31)

    # smaller banks (n random clips per attack), and banks without the tested attack; clean bank and clean test clips
    extra = []
    clean = (test_z[:1], test_keys[:1])
    attack = bank.attack.to_numpy()

    def sub_bank(keep):
        i = torch.from_numpy(np.flatnonzero(keep)).cuda()
        return bank_z[0][keep], bank_keys[0][i], bank_y[i], bank.speaker.to_numpy()[keep]

    for n in [5, 20, 50, 100]:
        for draw in range(draws):
            rng = np.random.default_rng(draw)
            keep = attack == 'bonafide'
            for a in ATTACKS:
                clips = np.flatnonzero(attack == a)
                keep[rng.choice(clips, min(n, len(clips)), replace=False)] = True
            lam, s = fuse_bank(*sub_bank(keep), *clean)
            extra.append(dict(model=name, kind='clips_per_attack', value=n, draw=draw, lam=lam, eer=eer(y, s[0])))
    for a in ATTACKS:
        lam, s = fuse_bank(*sub_bank(attack != a), *clean)
        keep = (y == 0) | (test.attack == a).to_numpy()
        extra.append(dict(model=name, kind='without_attack', value=a, draw=0, lam=lam, eer=eer(y[keep], s[0][keep])))

    for folder in ['eer', 'extra', 'layers']:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    (RUNS / 'scores').mkdir(exist_ok=True)
    np.savez(RUNS / 'scores' / f'{name}.npz', **saved)
    pd.DataFrame(extra).to_csv(OUT / 'extra' / f'{name}.csv', index=False)
    pd.DataFrame(grid).to_csv(OUT / 'layers' / f'{name}.csv', index=False)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(name, 'layer', layer, 'k', k, flush=True)


# ---------------------------------------------------------------- confidence intervals

# EER of one score vector under many clip weightings [boots, N], on the GPU
def weighted_eer(y, s, weights):
    order = torch.from_numpy(np.argsort(-s, kind='stable')).cuda()
    w = weights[:, order]
    spoof = torch.from_numpy(y).cuda()[order] == 1
    tpr = (w * spoof).cumsum(1)
    fpr = (w * ~spoof).cumsum(1)
    tpr = tpr / tpr[:, -1:]
    fpr = fpr / fpr[:, -1:]
    gap = 1 - tpr - fpr
    j = (gap <= 0).int().argmax(1, keepdim=True)
    i = (j - 1).clamp_min(0)
    g0, g1 = gap.gather(1, i), gap.gather(1, j)
    f0, f1 = fpr.gather(1, i), fpr.gather(1, j)
    t = torch.where(g0 > g1, g0 / (g0 - g1), 0.)
    return 100 * (f0 + t * (f1 - f0))[:, 0]


# 95% intervals from resampling test speakers. EERs are averaged over the seeds of a detector within each resample.
# 'change' is the paired difference to the same detector without retrieval.
def bootstrap(families, n_boot=1000):
    _, test = bank_and_test()
    y = test.label.to_numpy()
    codes, speakers = pd.factorize(test.speaker)
    rng = np.random.default_rng(0)
    counts = rng.multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)), size=n_boot)
    weights = torch.from_numpy(counts[:, codes]).double().cuda()
    rows = []
    for family, models in families.items():
        files = [np.load(RUNS / 'scores' / f'{m}.npz') for m in models]
        base = {}
        for system in files[0].files:
            for v, version in enumerate(versions('test')):
                boots = torch.stack([weighted_eer(y, f[system][v], weights) for f in files]).mean(0)
                value = np.mean([eer(y, f[system][v]) for f in files])
                if system == 'detector':
                    base[version] = value, boots
                lo, hi = np.percentile(boots.cpu(), [2.5, 97.5])
                dlo, dhi = np.percentile((boots - base[version][1]).cpu(), [2.5, 97.5])
                rows.append(dict(family=family, system=system, test=version, eer=value, lo=lo, hi=hi,
                                 change=value - base[version][0], change_lo=dlo, change_hi=dhi))
    pd.DataFrame(rows).to_csv(OUT / 'bootstrap.csv', index=False)


FAMILIES = {'audioinsight': ['audioinsight'],
            'xlsr_clean': [f'clean_s{s}' for s in SEEDS],
            'xlsr_noise': [f'noise_s{s}' for s in SEEDS]}


# Everything after training
def run_evaluation():
    for models in FAMILIES.values():
        for name in models:
            evaluate(name)
    bootstrap(FAMILIES)
    for name in FAMILIES['xlsr_clean'] + FAMILIES['xlsr_noise']:
        (OUT / 'training').mkdir(exist_ok=True)
        (OUT / 'training' / f'{name}.json').write_text((RUNS / name / 'info.json').read_text())
