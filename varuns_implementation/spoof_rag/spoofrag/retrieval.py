"""Retrieval keys, nearest neighbours, the kNN score and score fusion.

Keys are unit vectors, so similarity is the dot product.
kNN score: log-odds of a softmax(similarity / tau) weighted vote of the k = 10 nearest bank clips.
Fused score: z + lambda * knn_score, where z is the detector logit standardised on the validation clips.
"""
import numpy as np
import torch
from torch.nn import functional as F

from metrics import equal_error_rate

from .config import LAMBDAS


def eer(y, s):
    return 100 * equal_error_rate(np.asarray(y), np.asarray(s))


# AE embeddings for clips idx (all clips by default)
def embed_ae(D, model, idx=None, batch=512):
    if idx is None:
        idx = np.arange(len(D.rows))
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            frames = torch.from_numpy(D.frames[j]).cuda()
            out.append(model(D.h(j), frames, reconstruct=False)['embedding'].half())
    return torch.cat(out)


# Keys for every clip: AE embedding, or the standardised detector embedding if model is None
def keys_from(D, model=None):
    if model is not None:
        keys = torch.zeros(len(D.rows), 128, dtype=torch.half, device='cuda')
        emb = embed_ae(D, model, D.used).float()
        keys[torch.from_numpy(D.used).cuda()] = F.normalize(emb, dim=1).half()
        return keys
    x = torch.from_numpy(D.demb.astype(np.float32)).cuda()
    tr = D.idx('r_train')
    x = (x - x[tr].mean(0)) / (x[tr].std(0) + 1e-6)
    return F.normalize(x, dim=1).half()


# Soft kNN spoof probability (only used to pick AE checkpoints)
def knn_spoof(q, b, yb, k=10, tau=.1):
    sim, j = (q @ b.T).float().topk(min(k, len(b)), dim=1)
    return (torch.softmax(sim / tau, 1) * yb[j].float()).sum(1).cpu().numpy()


# kNN log-odds of queries q against bank b.
# delta=None uses the 10 nearest neighbours, otherwise all neighbours within delta of the best match.
# Returns (log-odds, mean number of neighbours used).
def dyn_lo(q, b, yb, delta, kmax=256, k=10, tau=.1, chunk=4096):
    sims, idxs = [], []
    for i in range(0, len(q), chunk):
        s, j = (q[i:i + chunk] @ b.T).float().topk(min(kmax, len(b)), dim=1)
        sims.append(s)
        idxs.append(j)
    sim, j = torch.cat(sims), torch.cat(idxs)
    labels = yb[j].float()

    keep = torch.zeros_like(sim, dtype=torch.bool)
    if delta is None:
        keep[:, :k] = True
    else:
        keep = sim >= sim[:, :1] - delta

    w = torch.softmax((sim / tau).masked_fill(~keep, -torch.inf), 1)
    p = (w * labels).sum(1).clamp(.01, .99)
    return torch.log(p / (1 - p)).cpu().numpy(), keep.sum(1).float().mean().item()


# Leave-one-out kNN log-odds: the queries q are in the bank b (sorted), so each query is excluded from its own neighbours
def loo_lo(keys, yt, q, b, k=10, tau=.1, chunk=4096):
    bt = torch.from_numpy(b).cuda()
    pos = torch.from_numpy(np.searchsorted(b, q)).cuda()   # position of each query in the bank
    out = []
    for i in range(0, len(q), chunk):
        sim = (keys[torch.from_numpy(q[i:i + chunk]).cuda()] @ keys[bt].T).float()
        sim[torch.arange(len(sim), device='cuda'), pos[i:i + chunk]] = -torch.inf
        s, j = sim.topk(k, 1)
        p = (torch.softmax(s / tau, 1) * yt[bt][j].float()).sum(1).clamp(.01, .99)
        out.append(torch.log(p / (1 - p)).cpu().numpy())
    return np.concatenate(out)


def fused(z, lo, lam):
    return lo if lam >= 1e6 else z + lam * lo


# Pick lambda with the lowest EER on the given clips (ties go to the smaller lambda).
# Returns (lambda, EER, EER for every lambda).
def select_lambda(y, z, lo, lambdas=LAMBDAS):
    grid = {lam: eer(y, fused(z, lo, lam)) for lam in lambdas}
    best = min(grid, key=lambda lam: (round(grid[lam], 6), lam))
    return best, grid[best], grid


# Top-k bank clips for each query, used by the branch and in-context LoRA.
# same_spk=True: skip clips of the query's speaker (training).
# drop_attack: boolean mask, for these queries skip clips of the query's own attack (attack dropout).
# random_seed: pick k random bank clips instead (control).
# Returns (similarities, clip indices).
def neighbours(D, keys, q, bank, k=16, same_spk=True, drop_attack=None, random_seed=None, chunk=2048):
    bt = torch.from_numpy(bank).cuda()
    xb = keys[bt]
    vals, idx = [], []
    for i in range(0, len(q), chunk):
        qi = torch.from_numpy(q[i:i + chunk]).cuda()
        sim = (keys[qi] @ xb.T).float()
        if same_spk:
            sim.masked_fill_(D.spk[qi][:, None] == D.spk[bt][None], -torch.inf)
        if drop_attack is not None:
            drop = torch.from_numpy(drop_attack[i:i + chunk]).cuda()
            same_attack = D.attc[qi][:, None] == D.attc[bt][None]
            sim.masked_fill_(drop[:, None] & same_attack, -torch.inf)
        if random_seed is not None:
            g = torch.Generator(device='cuda').manual_seed(random_seed + i)
            r = torch.rand(sim.shape, generator=g, device='cuda').masked_fill_(~torch.isfinite(sim), -1)
            pick = r.topk(k, dim=1).indices
            v = torch.gather(sim, 1, pick)
        else:
            v, pick = sim.topk(k, dim=1)
        vals.append(v)
        idx.append(bt[pick])
    return torch.cat(vals), torch.cat(idx)
