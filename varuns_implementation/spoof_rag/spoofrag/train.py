"""Training loops for the autoencoder, the cross-attention branch and LoRA.

Each module is trained only on its regime's training pool and the checkpoint is picked on the validation clips.
Branch and LoRA: AdamW (lr 3e-4, weight decay 1e-4), 10% warm-up then linear decay, gradient clipping at 1.
Each epoch samples cfg.per_epoch queries, half bona fide and half spread evenly over the attacks.
"""
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import save_json

from .data import loader
from .models import (Branch, Context, HiddenStateAutoencoder, ae_config, classify_features, context_forward, lora_model,
                     nparams, reconstruction_loss, supervised_contrastive_loss, train_mode)
from .retrieval import eer, embed_ae, knn_spoof, neighbours


# Linear warm-up over the first 10% of steps, then linear decay to 0
def warmup_linear(opt, steps):
    warm = max(1, steps // 10)

    def factor(s):
        return min((s + 1) / warm, max(0., (steps - s) / max(1, steps - warm)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


# n training queries: half bona fide, half split evenly over the pool's attacks
def sample_queries(D, pool, n, rng):
    attacks = sorted(set(D.att[pool]) - {'bonafide'})
    per = n // 2 // len(attacks)
    bona = pool[D.att[pool] == 'bonafide']
    parts = [rng.choice(bona, n // 2, replace=len(bona) < n // 2)]
    for a in attacks:
        clips = pool[D.att[pool] == a]
        parts.append(rng.choice(clips, per, replace=len(clips) < per))
    return rng.permutation(np.concatenate(parts))


# Batches for the AE with the same number of clips from every class (bona fide and each attack)
class Batches:
    def __init__(self, labels, batch_size, seed):
        self.groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        self.per = max(2, batch_size // len(self.groups))
        self.n = len(labels) // (self.per * len(self.groups))
        self.seed = seed

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        self.seed += 1
        for _ in range(self.n):
            yield np.concatenate([rng.choice(g, self.per, replace=len(g) < self.per) for g in self.groups]).tolist()


# ---------------------------------------------------------------- autoencoder

# Train the AE with SupCon over attack classes (plus reconstruction if it has a decoder).
# The checkpoint is picked by the kNN EER of the validation clips against 300 training clips per class.
# If a finished checkpoint exists it is loaded instead. Returns (model, checkpoint).
def train_ae(D, name, regime, channels, decoder=True, init=None, lr=3e-4, epochs=15, patience=3):
    cfg = D.cfg
    run = cfg.out / 'ae' / name
    if (run / 'best.pt').exists():
        ck = torch.load(run / 'best.pt', weights_only=True)
        if 'params' in ck:   # only finished runs have 'params', unfinished ones are retrained
            m = HiddenStateAutoencoder(ck['config']).cuda()
            m.load_state_dict(ck['model'])
            return m, ck
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    tr = D.idx(*cfg.reg[regime])
    classes = sorted(set(D.att[tr]))
    class_id = {c: i for i, c in enumerate(classes)}
    labels = torch.tensor([class_id[a] for a in D.att[tr]]).cuda()

    m = HiddenStateAutoencoder(ae_config(channels, decoder)).cuda()
    if init is not None:
        m.load_state_dict(init.state_dict())
    else:
        # input standardisation from 3,000 training clips (valid frames only)
        sub = np.sort(np.random.default_rng(cfg.seed).choice(tr, min(3000, len(tr)), replace=False))
        x = D.h(sub)
        valid = torch.arange(199, device='cuda')[None] < torch.from_numpy(D.frames[sub]).cuda()[:, None]
        frames = x[valid]
        m.mean.copy_(frames.mean(0))
        m.std.copy_(frames.std(0).clamp_min(1e-4))
        del x, frames

    # bank for checkpoint selection: 300 training clips per class (same seed for every class)
    sel_bank = []
    for c in classes:
        rng = np.random.default_rng(1 + 1000 * cfg.seed)
        sel_bank += list(rng.permutation(tr[D.att[tr] == c])[:300])
    sel_bank = np.array(sel_bank)
    val = D.idx('val')

    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    sampler = Batches(labels.cpu().numpy(), 64, 1000 * cfg.seed)
    if cfg.ae_per_epoch:
        sampler.n = min(sampler.n, cfg.ae_per_epoch // (sampler.per * len(sampler.groups)))

    best, stale, t_total, hist = np.inf, 0, 0., []
    for ep in range(1, epochs + 1):
        m.train()
        t0 = time.monotonic()
        for b in sampler:
            j = tr[b]
            res = m(D.h(j), torch.from_numpy(D.frames[j]).cuda(), reconstruct=decoder)
            loss = supervised_contrastive_loss(res['embedding'], labels[b], 0.1)
            if decoder:
                loss = loss + reconstruction_loss(res)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.)
            opt.step()
        sched.step()
        t_total += time.monotonic() - t0

        e = embed_ae(D, m, np.concatenate([val, sel_bank]))
        score = eer(D.y[val], knn_spoof(e[:len(val)], e[len(val):], D.yt[sel_bank]))
        hist.append(dict(epoch=ep, val_knn_eer=score))
        print(name, hist[-1], flush=True)
        if score < best:
            best, stale = score, 0
            torch.save(dict(config=ae_config(channels, decoder), model=m.state_dict(), epoch=ep), run / 'best.pt')
        else:
            stale += 1
        if stale >= patience:
            break

    ck = torch.load(run / 'best.pt', weights_only=True)
    m.load_state_dict(ck['model'])
    ck.update(seconds=t_total, params=nparams(m), val_knn_eer=best, history=hist)
    torch.save(ck, run / 'best.pt')
    return m, ck


def load_ae(path):
    ck = torch.load(path, weights_only=True)
    assert 'params' in ck, path   # must be a finished run
    m = HiddenStateAutoencoder(ck['config']).cuda()
    m.load_state_dict(ck['model'])
    return m


# ---------------------------------------------------------------- cross-attention branch

# Detector scores for clips q after the branch has updated H using neighbours nb = (similarities, indices)
def branch_scores(D, det, model, keys, q, nb, batch=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(q), batch):
            j = q[i:i + batch]
            sim, ix = nb[0][i:i + batch], nb[1][i:i + batch]
            query_keys = keys[torch.from_numpy(j).cuda()].float()
            h = model(D.h(j), keys[ix].float(), D.yt[ix], sim, query_keys)
            out.append(classify_features(det, h).cpu())
    return torch.cat(out).numpy()


# Train two branches from the same initialisation:
#   'retrieved' uses the 16 nearest clips of the training pool (excluding the query's speaker)
#   'random' uses 16 random pool clips (control)
# Returns ({name: model}, info).
def train_branch(D, det, tag, keys, regime, token, width, diff=False, bona_only=False):
    cfg = D.cfg
    run = cfg.out / 'branch' / tag
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    def bank_filter(b):
        return b[D.att[b] == 'bonafide'] if bona_only else b

    pool = D.idx(*cfg.reg[regime])
    train_bank = bank_filter(pool)
    models = {n: Branch(keys.shape[1], token, width, diff).cuda() for n in ['retrieved', 'random']}
    models['random'].load_state_dict(models['retrieved'].state_dict())

    steps = cfg.epochs * (cfg.per_epoch // 64)
    opt = {n: torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4) for n, m in models.items()}
    sched = {n: warmup_linear(o, steps) for n, o in opt.items()}

    v = D.idx('val')
    val_bank = bank_filter(D.idx(*cfg.banks['b0']))
    val_nb = {'retrieved': neighbours(D, keys, v, val_bank, same_spk=False),
              'random': neighbours(D, keys, v, val_bank, same_spk=False, random_seed=7 + 10**6 * cfg.seed)}

    best, t_total = {n: np.inf for n in models}, 0.
    for ep in range(1, cfg.epochs + 1):
        rng = np.random.default_rng(1000 * cfg.seed + 100 + ep)
        q = sample_queries(D, pool, cfg.per_epoch, rng)
        t0 = time.monotonic()
        nb = {'retrieved': neighbours(D, keys, q, train_bank),
              'random': neighbours(D, keys, q, train_bank, random_seed=1000 * ep + 10**6 * cfg.seed)}
        for m in models.values():
            m.train()
        for i in range(0, len(q), 64):
            j = q[i:i + 64]
            h = D.h(j)
            target = D.yt[j].float()
            query_keys = keys[torch.from_numpy(j).cuda()].float()
            for n, m in models.items():
                sim, ix = nb[n][0][i:i + 64], nb[n][1][i:i + 64]
                logit = classify_features(det, m(h, keys[ix].float(), D.yt[ix], sim, query_keys))
                loss = F.binary_cross_entropy_with_logits(logit, target)
                opt[n].zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.)
                opt[n].step()
                sched[n].step()
        t_total += (time.monotonic() - t0) / 2   # time per branch

        for n, m in models.items():
            e = eer(D.y[v], branch_scores(D, det, m, keys, v, val_nb[n]))
            if e < best[n]:
                best[n] = e
                torch.save(m.state_dict(), run / f'{n}.pt')

    for n in models:
        models[n].load_state_dict(torch.load(run / f'{n}.pt', weights_only=True))
    info = dict(params=nparams(models['retrieved']), val_eer=round(best['retrieved'], 3),
                val_eer_random=round(best['random'], 3), train_seconds=round(t_total, 1))
    return models, info


# Saved branches of a finished run
def load_branch(D, tag, emb_dim, token, width, diff=False):
    out = {}
    for n in ['retrieved', 'random']:
        m = Branch(emb_dim, token, width, diff).cuda()
        m.load_state_dict(torch.load(D.cfg.out / 'branch' / tag / f'{n}.pt', weights_only=True))
        out[n] = m
    return out


# ---------------------------------------------------------------- LoRA and in-context LoRA

# Scores for clips q computed from audio (detector with LoRA, optionally with context tokens)
def run_scores(D, model, q, ctx_module=None, ctx_fn=None, batch=64):
    model.eval()
    if ctx_module is not None:
        ctx_module.eval()
    out = []
    with torch.no_grad():
        for i, (_, _, wave) in enumerate(loader([D.rows[j] for j in q], batch)):
            sl = slice(i * batch, i * batch + len(wave))
            ctx = ctx_fn(sl) if ctx_fn is not None else None
            out.append(context_forward(model, wave.cuda(non_blocking=True), ctx_module, ctx).cpu())
    return torch.cat(out).numpy()


# Returns a function that gives the context (keys, labels, similarities) for a slice of queries
def ctx_from(D, keys, nb):
    sim, ix = nb
    return lambda sl: (keys[ix[sl]].float(), D.yt[ix[sl]], sim[sl])


# Plain LoRA (keys=None) or in-context LoRA (k retrieved clips added as tokens).
# pool: indices of the training clips.
# attack_dropout: during training, how often the query's own attack is hidden from its neighbours.
# warm_ctx_epochs: epochs at the start where only the context module trains.
# init: LoRA checkpoint to continue from. seed: overrides cfg.seed.
# Returns (model, context module or None, info).
def train_lora(D, tag, rank, pool, keys=None, attack_dropout=0.3, k=16, init_bias=-5., warm_ctx_epochs=0,
               init=None, out=None, seed=None):
    cfg = D.cfg
    seed = cfg.seed if seed is None else seed
    run = (out or cfg.out / 'lora') / tag
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    model = lora_model(rank)
    icl = keys is not None
    if init is not None:
        model.load_state_dict(torch.load(init, weights_only=True)['lora'], strict=False)
    ctxm = Context(keys.shape[1], init_bias=init_bias).cuda() if icl else None

    adapters = [p for p in model.parameters() if p.requires_grad]
    groups = [{'params': adapters, 'lr': 3e-4, 'weight_decay': 1e-4}]
    if icl:
        groups.append({'params': [p for n, p in ctxm.named_parameters() if n != 'bias'], 'lr': 3e-4, 'weight_decay': 1e-4})
        groups.append({'params': [ctxm.bias], 'lr': 1e-2, 'weight_decay': 0.})
    opt = torch.optim.AdamW(groups)
    sched = warmup_linear(opt, cfg.epochs * (cfg.per_epoch // 32))
    trainable = [p for g in groups for p in g['params']]

    v = D.idx('val')
    val_ctx = None
    if icl:
        val_ctx = ctx_from(D, keys, neighbours(D, keys, v, D.idx(*cfg.banks['b0']), k=k, same_spk=False))

    best, t_total, hist = np.inf, 0., []
    for ep in range(1, cfg.epochs + 1):
        rng = np.random.default_rng(1000 * seed + 100 + ep)
        q = sample_queries(D, pool, cfg.per_epoch, rng)
        ctx_fn = None
        if icl:
            drop = rng.random(len(q)) < attack_dropout
            ctx_fn = ctx_from(D, keys, neighbours(D, keys, q, pool, k=k, drop_attack=drop))

        train_mode(model)
        model.classifier.eval()
        if icl:
            ctxm.train()
        for p in adapters:
            p.requires_grad_(ep > warm_ctx_epochs)

        torch.cuda.synchronize()
        t0 = time.monotonic()
        for i, (_, _, wave) in enumerate(loader([D.rows[j] for j in q], 32)):
            sl = slice(i * 32, i * 32 + len(wave))
            logit = context_forward(model, wave.cuda(non_blocking=True), ctxm, ctx_fn(sl) if icl else None)
            loss = F.binary_cross_entropy_with_logits(logit, D.yt[q[sl]].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.)
            opt.step()
            sched.step()
        torch.cuda.synchronize()
        t_total += time.monotonic() - t0

        e = eer(D.y[v], run_scores(D, model, v, ctxm, val_ctx))
        hist.append(round(e, 3))
        print(tag, dict(epoch=ep, val_eer=round(e, 3), seconds=round(t_total, 1)), flush=True)
        if e < best:
            best = e
            lora_weights = {n: t for n, t in model.state_dict().items() if 'lora' in n}
            torch.save(dict(lora=lora_weights, ctx=ctxm.state_dict() if icl else None, epoch=ep), run / 'best.pt')

    ck = torch.load(run / 'best.pt', weights_only=True)
    model.load_state_dict(ck['lora'], strict=False)
    if icl:
        ctxm.load_state_dict(ck['ctx'])
    info = dict(params=sum(p.numel() for p in trainable), val_eer=round(best, 3), val_hist=hist,
                train_seconds=round(t_total, 1), epoch=ck['epoch'])
    save_json(run / 'info.json', info)
    return model, ctxm, info


# LoRA (and context module) from a saved best.pt
def load_lora(path, rank, keys_dim=None):
    ck = torch.load(path, weights_only=True)
    model = lora_model(rank)
    model.load_state_dict(ck['lora'], strict=False)
    ctxm = None
    if keys_dim is not None and ck.get('ctx') is not None:
        ctxm = Context(keys_dim).cuda()
        ctxm.load_state_dict(ck['ctx'])
    info_path = path.parent / 'info.json'
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    return model, ctxm, info
