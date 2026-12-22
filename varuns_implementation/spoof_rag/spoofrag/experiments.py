"""Experiment drivers. Each appends one JSON row per result to a results.jsonl and writes 'done' markers,
so a driver can be restarted after an interruption.

  run_suite(cfg)              main suite for one (scale, variant, seed)
  run_forgetting(scale)       LoRA updates vs retrieval on the old domain (LA19 eval)
  run_oracle_lambda(variant)  diagnostic: test EER for every lambda (chosen on test, not a valid result)

Experiment names in results.jsonl:
  E0_detemb_trainfree              kNN fusion on the detector's embedding (nothing trained)
  E1_dec_{S,M}_{regime}            AE with decoder + kNN fusion
  E2_nodec_{S,M}_{regime}          AE without decoder + kNN fusion
  E3_xattn_{S,M}_{regime}          cross-attention branch on detector-embedding keys
  E4_{dec,nodec}_{S,M}_{regime}    AE keys + branch (half the budget each)
  E5_lora_r{3,12}_{regime}         LoRA
  RAD_diff_{labelled,bonaonly}_M_ood   branch with RAD-style difference tokens
  icl_r12_ood_b0init[_warm]        in-context LoRA
"""
import json
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from detector import load_detector

from .config import BUDGET, DELTAS, LAMBDAS, LORA_RANK, ROOT, Setup
from .data import Data
from .models import fit_ae, fit_branch
from .retrieval import dyn_lo, eer, embed_ae, fused, keys_from, loo_lo, neighbours, select_lambda
from .train import branch_scores, ctx_from, load_ae, load_lora, run_scores, train_ae, train_branch, train_lora


def logger(path):
    def log(entry):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'a') as f:
            f.write(json.dumps(entry) + '\n')
        print(json.dumps(entry), flush=True)
    return log


# ---------------------------------------------------------------- evaluation

# AE + kNN fusion. delta and lambda are chosen once on the validation clips with bank b0,
# then used for every test bank. Two rules: fixed_k10 (k = 10) and dynamic (k set by delta).
def eval_knn_fusion(D, keys, regime, tag, params, per_update):
    cfg = D.cfg
    v, b0 = D.idx('val'), D.idx(*cfg.banks['b0'])
    rows = []
    for rule, deltas in [('fixed_k10', [None]), ('dynamic', DELTAS)]:
        grid = {}
        for d in deltas:
            lo, _ = dyn_lo(keys[v], keys[b0], D.yt[b0], d)
            for lam in LAMBDAS:
                grid[(d, lam)] = eer(D.y[v], fused(D.z[v], lo, lam))
        # lowest EER (ties: fixed k first, then the smaller lambda)
        d, lam = min(grid, key=lambda k: (round(grid[k], 6), k[0] is not None, k[1]))

        for bank in cfg.test_banks[regime]:
            b = D.idx(*cfg.banks[bank])
            for qrole in ['test', 'la_eval']:
                q = D.idx(qrole)
                lo, n_used = dyn_lo(keys[q], keys[b], D.yt[b], d)
                rows.append(dict(exp=tag, method='knn_fusion', rule=rule, regime=regime, bank=bank, query=qrole,
                                 delta=d, lambda_=lam, val_eer=round(grid[(d, lam)], 3),
                                 eer=round(eer(D.y[q], fused(D.z[q], lo, lam)), 3), mean_neighbours=round(n_used, 1),
                                 params=params, per_update_params=per_update))
    return rows


# kNN fusion on the detector's embedding (nothing trained). Two ways to pick lambda, neither uses test data:
#   val:          on the validation clips with bank b0
#   support_loo:  leave-one-out on the new-attack clips in the bank
def eval_trainfree(D):
    cfg = D.cfg
    keys = keys_from(D)
    v, b0 = D.idx('val'), D.idx(*cfg.banks['b0'])
    lambdas = [lam for lam in LAMBDAS if lam < 1e6]
    lo_v, _ = dyn_lo(keys[v], keys[b0], D.yt[b0], None)
    lam_v, e_v, _ = select_lambda(D.y[v], D.z[v], lo_v, lambdas)

    rows = []
    for bank in cfg.test_banks['ood']:
        b = D.idx(*cfg.banks[bank])
        support = np.setdiff1d(b, b0)
        rules = [('val', lam_v, e_v)]
        if len(support):
            lam_s, e_s, _ = select_lambda(D.y[support], D.z[support], loo_lo(keys, D.yt, support, b), lambdas)
            rules.append(('support_loo', lam_s, e_s))
        for rule, lam, sel_eer in rules:
            for qrole in ['test', 'la_eval']:
                q = D.idx(qrole)
                lo, _ = dyn_lo(keys[q], keys[b], D.yt[b], None)
                rows.append(dict(exp='E0_detemb_trainfree', method='knn_fusion_trainfree', rule=rule, regime='ood',
                                 bank=bank, query=qrole, lambda_=lam, val_eer=round(sel_eer, 3),
                                 eer=round(eer(D.y[q], fused(D.z[q], lo, lam)), 3), params=0, per_update_params=0))
    return rows


# Branch test EER for every bank, plus two controls at the largest bank:
#   random_neighbours: the trained branch is given random bank clips
#   random_twin:       the branch that was trained with random clips
def eval_branch(D, det, models, keys, tag, regime, info, token, width, diff=False, bona_only=False,
                ae_params=0, ae_per_update=0):
    cfg = D.cfg

    def bank_filter(b):
        return b[D.att[b] == 'bonafide'] if bona_only else b

    p = info['params']
    base = dict(exp=tag, method='branch', regime=regime, token=token, width=width, diff=diff, bona_only=bona_only,
                params=p + ae_params, branch_params=p, per_update_params=0 if regime == 'ood' else p + ae_per_update,
                val_eer=info['val_eer'], train_seconds=info['train_seconds'])
    rows = []
    for bank in cfg.test_banks[regime]:
        b = bank_filter(D.idx(*cfg.banks[bank]))
        for qrole in ['test', 'la_eval']:
            q = D.idx(qrole)
            nb = neighbours(D, keys, q, b, same_spk=False)
            scores = branch_scores(D, det, models['retrieved'], keys, q, nb)
            rows.append(dict(base, bank=bank, query=qrole, eer=round(eer(D.y[q], scores), 3)))

    q = D.idx('test')
    big = cfg.test_banks[regime][-1]
    b = bank_filter(D.idx(*cfg.banks[big]))
    random_nb = neighbours(D, keys, q, b, same_spk=False, random_seed=99 + 10**6 * cfg.seed)
    scores = branch_scores(D, det, models['retrieved'], keys, q, random_nb)
    rows.append(dict(base, bank=big, query='test', control='random_neighbours', eer=round(eer(D.y[q], scores), 3)))
    scores = branch_scores(D, det, models['random'], keys, q, random_nb)
    rows.append(dict(base, bank=big, query='test', control='random_twin', val_eer=info['val_eer_random'],
                     eer=round(eer(D.y[q], scores), 3)))
    return rows


def eval_lora(D, tag, regime, model, info):
    rows = []
    for qrole in ['test', 'la_eval']:
        q = D.idx(qrole)
        rows.append(dict(exp=tag, method='lora', regime=regime, query=qrole, eer=round(eer(D.y[q], run_scores(D, model, q)), 3),
                         params=info['params'], per_update_params=0 if regime == 'ood' else info['params'],
                         val_eer=info['val_eer'], train_seconds=info['train_seconds']))
    return rows


# In-context LoRA: every test bank, random neighbours, and no context at all
def eval_icl(D, tag, model, ctxm, keys, info, ae_params):
    cfg = D.cfg
    base = dict(exp=tag, method='icl_lora', regime='ood', params=info['params'], ae_params=ae_params,
                val_eer=info['val_eer'], train_seconds=info['train_seconds'],
                bias_mean=round(float(ctxm.bias.mean()), 3), bias_std=round(float(ctxm.bias.std()), 3))
    conditions = [('ae_frozen', b, {}) for b in cfg.test_banks['ood']]
    conditions.append(('random_neighbours', cfg.big, dict(random_seed=99 + 10**6 * cfg.seed)))
    conditions.append(('no_context', 'b0', None))

    rows = []
    for cond, bank, kw in conditions:
        queries = ['test', 'la_eval'] if cond == 'ae_frozen' and bank == cfg.big else ['test']
        for qrole in queries:
            q = D.idx(qrole)
            if kw is None:
                scores = run_scores(D, model, q, None, None)
            else:
                nb = neighbours(D, keys, q, D.idx(*cfg.banks[bank]), same_spk=False, **kw)
                scores = run_scores(D, model, q, ctxm, ctx_from(D, keys, nb))
            rows.append(dict(base, condition=cond, bank=bank, query=qrole, per_update_params=0,
                             eer=round(eer(D.y[q], scores), 3)))
    return rows


# ---------------------------------------------------------------- drivers

# Widths that match each budget: AE channels and branch (token, width)
def module_sizes():
    sizes = {}
    for b, target in BUDGET.items():
        sizes[b] = dict(dec=fit_ae(target, True), nodec=fit_ae(target, False), xattn=fit_branch(target, 768),
                        half_dec=fit_ae(target / 2, True), half_nodec=fit_ae(target / 2, False),
                        half_xattn=fit_branch(target / 2, 128))
    return sizes


# Every method of the main suite for one Setup, results go to cfg.out/results.jsonl
def run_suite(cfg, icl=True):
    D = Data(cfg)
    det = load_detector('cuda')[0].eval().requires_grad_(False)
    log = logger(cfg.out / 'results.jsonl')

    def done(p):
        return (cfg.out / p).exists()

    if not done('trainfree_done'):
        for r in eval_trainfree(D):
            log(r)
        (cfg.out / 'trainfree_done').touch()
    sizes = module_sizes()
    (cfg.out / 'sizes.json').write_text(json.dumps(sizes))
    det_keys = keys_from(D)

    def branch(tag, keys, regime, token, width, ae_params=0, ae_per_update=0, **kw):
        if done(f'branch/{tag}/done'):
            return
        models, info = train_branch(D, det, tag, keys, regime, token, width, **kw)
        for r in eval_branch(D, det, models, keys, tag, regime, info, token, width,
                             ae_params=ae_params, ae_per_update=ae_per_update, **kw):
            log(r)
        (cfg.out / 'branch' / tag / 'done').touch()

    for b in BUDGET:
        for regime in cfg.regimes:
            # E1 / E2: AE + kNN fusion
            for kind, dec in [('dec', True), ('nodec', False)]:
                tag = f'E{1 if dec else 2}_{kind}_{b}_{regime}'
                c, _ = sizes[b][kind]
                ae, ck = train_ae(D, f'{kind}_{b}_{regime}', regime, [c] * 3, dec)
                if not done(f'knn/{tag}'):
                    per_update = ck['params'] if regime != 'ood' else 0
                    for r in eval_knn_fusion(D, keys_from(D, ae), regime, tag, ck['params'], per_update):
                        log(r)
                    (cfg.out / 'knn').mkdir(exist_ok=True)
                    (cfg.out / 'knn' / tag).touch()

            # E3: branch on detector-embedding keys
            t, w, _ = sizes[b]['xattn']
            branch(f'E3_xattn_{b}_{regime}', det_keys, regime, t, w)

            # E4: AE keys + branch, half the budget each
            kinds = [('dec', True), ('nodec', False)] if b == 'M' else [('dec', True)]
            for kind, dec in kinds:
                c, _ = sizes[b][f'half_{kind}']
                ae, ck = train_ae(D, f'half_{kind}_{b}_{regime}', regime, [c] * 3, dec)
                t, w, _ = sizes[b]['half_xattn']
                branch(f'E4_{kind}_{b}_{regime}', keys_from(D, ae), regime, t, w, ae_params=ck['params'],
                       ae_per_update=ck['params'] if regime != 'ood' else 0)

    # RAD-style difference tokens, labelled bank and bona-fide-only bank
    t, w, _ = fit_branch(BUDGET['M'], 768, diff=True)
    branch('RAD_diff_labelled_M_ood', det_keys, 'ood', t, w, diff=True)
    branch('RAD_diff_bonaonly_M_ood', det_keys, 'ood', t, w, diff=True, bona_only=True)
    del det
    torch.cuda.empty_cache()

    # E5: LoRA
    for b, rank in LORA_RANK.items():
        for regime in cfg.regimes:
            tag = f'E5_lora_r{rank}_{regime}'
            if done(f'lora/{tag}/done'):
                continue
            m, _, info = train_lora(D, tag, rank, D.idx(*cfg.reg[regime]))
            for row in eval_lora(D, tag, regime, m, info):
                log(row)
            (cfg.out / 'lora' / tag / 'done').touch()
            del m
            torch.cuda.empty_cache()

    # in-context LoRA with the budget-M AE keys
    if icl:
        c, _ = sizes['M']['dec']
        ae, ck = train_ae(D, 'dec_M_ood', 'ood', [c] * 3, True)
        keys = keys_from(D, ae)
        variants = [('icl_r12_ood_b0init', dict(init_bias=0.)),
                    ('icl_r12_ood_b0init_warm', dict(init_bias=0., warm_ctx_epochs=1))]
        for tag, kw in variants:
            if done(f'lora/{tag}/done'):
                continue
            m, ctxm, info = train_lora(D, tag, LORA_RANK['M'], D.idx(*cfg.reg['ood']), keys=keys, **kw)
            for row in eval_icl(D, tag, m, ctxm, keys, info, ck['params']):
                log(row)
            (cfg.out / 'lora' / tag / 'done').touch()
            del m, ctxm
            torch.cuda.empty_cache()


# Does updating for the new attacks hurt the old domain (LA19 eval)?
# LoRA conditions (checkpoints picked on ASVspoof 5 dev, never on LA19):
#   a5train     ASVspoof 5 train only
#   newonly     new clips only
#   joint       ASVspoof 5 train + new clips
#   sequential  a5train, then new clips
#   replay      new clips + all LA19 train clips
# New clips = bona fide support clips + all support clips of the largest bank.
# Retrieval (nothing retrained): AE + kNN fusion (lambda = 1) and detector-embedding kNN (lambda = 8),
# with a bank of ASVspoof 5 train + new clips, with and without the LA19 train clips.
# At full scale a5train and joint are the suite's E5 runs, so their checkpoints are reused.
def run_forgetting(scale, ranks=(12, 3), seeds=(0, 1, 2)):
    cfg = Setup(scale, 'a5', 0)
    D = Data(cfg)
    rr = D.raw_role
    out = ROOT / f'runs/spoof_rag/forgetting_{scale}'
    log = logger(out / 'results.jsonl')
    full = scale == 'full'
    new = ['sup_bona', 'sup_k5', 'sup_k100x', 'sup_kallx' if full else 'sup_k500x']
    pools = {'a5train': ['a5_train'], 'newonly': new, 'joint': ['a5_train'] + new,
             'replay': new + ['la19_train'], 'sequential': new}
    Q = ['la_eval', 'test', 'a5_val']

    def save(tag, scores):
        (out / 'scores').mkdir(parents=True, exist_ok=True)
        np.savez(out / 'scores' / f'{tag}.npz', **scores)

    if not (out / 'retrieval_done').exists():
        keysets = []
        # full scale: the AE of every suite seed, medium: seed 0 only
        for k in ([0, 1, 2] if full else [0]):
            ae = load_ae(Setup(scale, 'a5', k).out / 'ae' / 'dec_M_ood' / 'best.pt')
            keys = F.normalize(embed_ae(D, ae, np.arange(len(D.rows))).float(), dim=1).half()
            keysets.append(('ae_knn_fusion', keys, 1.0, f'_s{k}' if full else ''))
            del ae
            torch.cuda.empty_cache()
        x = torch.from_numpy(D.demb.astype(np.float32)).cuda()
        tr = np.flatnonzero(rr == 'a5_train')
        keys = F.normalize((x - x[tr].mean(0)) / (x[tr].std(0) + 1e-6), dim=1).half()
        keysets.append(('trainfree_knn', keys, 8.0, ''))

        banks = {'new': np.flatnonzero(np.isin(rr, ['a5_train'] + new)),
                 'new+la19': np.flatnonzero(np.isin(rr, ['a5_train', 'la19_train'] + new))}
        for name, keys, lam, suffix in keysets:
            for bname, b in banks.items():
                scores = {}
                for q in Q:
                    idx = np.flatnonzero(rr == q)
                    lo, _ = dyn_lo(keys[idx], keys[b], D.yt[b], None)
                    scores[q] = fused(D.z[idx], lo, lam)
                    log(dict(method=name, bank=bname, lambda_=lam, tag=f'{name}_{bname}{suffix}', query=q,
                             eer=round(eer(D.y[idx], scores[q]), 3)))
                save(f'{name}_{bname}{suffix}', scores)

        scores = {q: D.logit[np.flatnonzero(rr == q)] for q in Q}
        for q in Q:
            log(dict(method='frozen_detector', tag='frozen', query=q, eer=round(eer(D.y[np.flatnonzero(rr == q)], scores[q]), 3)))
        save('frozen', scores)
        (out / 'retrieval_done').touch()

    for rank in ranks:
        for seed in seeds:
            for cond in ['a5train', 'newonly', 'joint', 'sequential', 'replay']:
                tag = f'{cond}_r{rank}_s{seed}'
                if (out / 'lora' / tag / 'done').exists():
                    continue
                if full and cond in ('a5train', 'joint'):
                    suite_run = 'a5' if seed == 0 else f'a5_s{seed}'
                    regime = 'ood' if cond == 'a5train' else 'idall'
                    src = ROOT / 'runs/spoof_rag/full_suite' / suite_run / 'lora' / f'E5_lora_r{rank}_{regime}'
                    (out / 'lora' / tag).mkdir(parents=True, exist_ok=True)
                    shutil.copy(src / 'best.pt', out / 'lora' / tag / 'best.pt')
                    model, _, info = load_lora(out / 'lora' / tag / 'best.pt', rank)
                    info['reused_from'] = str(src.relative_to(ROOT))
                else:
                    init = out / 'lora' / f'a5train_r{rank}_s{seed}' / 'best.pt' if cond == 'sequential' else None
                    pool = np.flatnonzero(np.isin(rr, pools[cond]))
                    model, _, info = train_lora(D, tag, rank, pool, init=init, out=out / 'lora', seed=seed)

                scores = {}
                for q in Q:
                    idx = np.flatnonzero(rr == q)
                    scores[q] = run_scores(D, model, idx)
                    extra = {k: v for k, v in info.items() if k in ('val_eer', 'val_hist', 'train_seconds', 'epoch', 'reused_from')}
                    log(dict(method='lora', cond=cond, rank=rank, seed=seed, tag=tag, query=q,
                             eer=round(eer(D.y[idx], scores[q]), 3), **extra))
                save(tag, scores)
                (out / 'lora' / tag / 'done').touch()
                del model
                torch.cuda.empty_cache()


# Full scale only. Test EER of kNN fusion for every lambda, for the detector embedding and the
# old-data AEs (both budgets, with and without decoder, seeds 0-2). Lambda is chosen on TEST here,
# so this only shows whether an encoder can separate the new attacks at all. Nothing is trained.
def run_oracle_lambda(variant):
    cfg = Setup('full', variant, 0)
    D = Data(cfg)
    path = ROOT / 'runs/spoof_rag/full_oracle_lambda' / f'results_{variant}.jsonl'
    path.unlink(missing_ok=True)
    log = logger(path)
    q = D.idx('test')

    def sweep(keys, encoder, seed):
        for bank in ['b0', 'b5', 'b100', 'ball']:
            b = D.idx(*cfg.banks[bank])
            lo, _ = dyn_lo(keys[q], keys[b], D.yt[b], None)
            eers = {f'{lam:g}': round(eer(D.y[q], fused(D.z[q], lo, lam)), 3) for lam in LAMBDAS}
            log(dict(variant=variant, encoder=encoder, seed=seed, bank=bank, eer=eers))

    sweep(keys_from(D), 'detector_emb', None)
    for seed in [0, 1, 2]:
        for b in ['S', 'M']:
            for kind in ['dec', 'nodec']:
                ae = load_ae(Setup('full', variant, seed).out / 'ae' / f'{kind}_{b}_ood' / 'best.pt')
                sweep(keys_from(D, ae), f'{kind}_{b}', seed)
                del ae
                torch.cuda.empty_cache()
