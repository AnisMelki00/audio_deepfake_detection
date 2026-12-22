"""Load the saved results in spoof_rag/results/ and make the tables and figures for the notebooks.

results/
  {medium,full}/<variant>[_s<seed>].jsonl   suite results
  {medium,full}/sizes.json                  module widths for each budget
  {medium,full}/data_summary.json           clips per role and frozen-detector EER
  reduced/<variant>.jsonl                   first, smaller suite (older scripts, results only)
  forgetting/{medium,full}/                 results.jsonl, scores/<tag>.npz, queries.npz
  oracle_lambda/full_<variant>.jsonl        lambda sweep on test (diagnostic)
  encoder_comparison/                       early encoder study (older scripts, results only)
"""
import json
import shutil

import numpy as np
import pandas as pd

from .config import RESULTS, ROOT

KEY = ['exp', 'method', 'rule', 'bank', 'query', 'control', 'condition']
SEEDS = {'medium': [0], 'full': [0, 1, 2]}
BANK_LABEL = {'b0': '0', 'b5': '5', 'b100': '100', 'b300': '300', 'b500': '500', 'ball': 'all'}


# Show the source code of functions or classes in a notebook
def show_code(*objs):
    from inspect import getsource
    from IPython.display import Markdown, display
    for o in objs:
        display(Markdown(f"```python\n{getsource(o)}```"))


# ---------------------------------------------------------------- copy results from runs/ into results/

def export():
    import csv
    from metrics import equal_error_rate
    runs = ROOT / 'runs/spoof_rag'

    for scale in ['medium', 'full']:
        d = RESULTS / scale
        d.mkdir(parents=True, exist_ok=True)
        for v in ['a5', 'la19']:
            for s in SEEDS[scale]:
                name = v if s == 0 else f'{v}_s{s}'
                shutil.copy(runs / f'{scale}_suite' / name / 'results.jsonl', d / f'{name}.jsonl')
        shutil.copy(runs / f'{scale}_suite/a5/sizes.json', d / 'sizes.json')

        # data summary: clips, bona fide, speakers and attacks per role, and the frozen-detector EER
        rows = list(csv.DictReader(open(runs / f'{scale}_suite/cache/manifest.csv')))
        role = np.array([r['rrole'] for r in rows])
        y = np.array([int(r['label']) for r in rows])
        spk = np.array([r['speaker_id'] for r in rows])
        att = np.array([r['attack_id'] for r in rows])
        logit = np.load(runs / f'{scale}_suite/cache/logit.npy')
        roles = {}
        for r in dict.fromkeys(role):
            m = role == r
            roles[r] = dict(clips=int(m.sum()), bona_fide=int((m & (y == 0)).sum()), speakers=len(set(spk[m])),
                            attacks=sorted(set(att[m & (y == 1)])))
        det_eer = {r: round(100 * equal_error_rate(y[role == r], logit[role == r]), 3)
                   for r in ['a5_val', 'la19_val', 'test', 'la_eval']}
        (d / 'data_summary.json').write_text(json.dumps({'roles': roles, 'detector_eer': det_eer}, indent=1))

        f = RESULTS / 'forgetting' / scale
        (f / 'scores').mkdir(parents=True, exist_ok=True)
        shutil.copy(runs / f'forgetting_{scale}/results.jsonl', f / 'results.jsonl')
        for p in (runs / f'forgetting_{scale}/scores').glob('*.npz'):
            shutil.copy(p, f / 'scores' / p.name)
        queries = {}
        for q in ['la_eval', 'test', 'a5_val']:
            queries[f'y_{q}'] = y[role == q]
            queries[f'spk_{q}'] = spk[role == q]
        np.savez(f / 'queries.npz', **queries)

    (RESULTS / 'reduced').mkdir(exist_ok=True)
    for v, src in [('a5', 'reduced'), ('la19', 'reduced_la19')]:
        shutil.copy(runs / src / 'results.jsonl', RESULTS / 'reduced' / f'{v}.jsonl')
    (RESULTS / 'oracle_lambda').mkdir(exist_ok=True)
    for v in ['a5', 'la19']:
        shutil.copy(runs / f'full_oracle_lambda/results_{v}.jsonl', RESULTS / 'oracle_lambda' / f'full_{v}.jsonl')
    e = RESULTS / 'encoder_comparison'
    e.mkdir(exist_ok=True)
    shutil.copy(ROOT / 'reports/spoof_rag/results_tables.md', e / 'results_tables.md')
    for n in ['cluster_metrics_all.csv', 'cluster_metrics_la19.csv']:
        shutil.copy(runs / 'cluster' / n, e / n)


# ---------------------------------------------------------------- suite results

def _jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


# Re-runs append rows, so keep the last row of each condition
def _dedup(rows):
    seen = {}
    for r in rows:
        seen[tuple(str(r.get(k)) for k in KEY)] = r
    return list(seen.values())


# All suite rows of one scale and setting, with a 'seed' column
def suite(scale, variant):
    out = []
    for s in SEEDS[scale]:
        name = variant if s == 0 else f'{variant}_s{s}'
        for r in _dedup(_jsonl(RESULTS / scale / f'{name}.jsonl')):
            out.append(dict(r, seed=s))
    df = pd.DataFrame(out)
    for k in KEY:
        df[k] = df[k].astype(object).where(df[k].notna(), None) if k in df else None
    return df


def reduced(variant):
    rows = _dedup(_jsonl(RESULTS / 'reduced' / f'{variant}.jsonl'))
    return pd.DataFrame([dict(r, seed=0) for r in rows])


# Rows matching all keyword filters (None matches a missing value)
def pick(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= df[k].isna().to_numpy() if v is None else (df[k] == v).to_numpy()
    return df[m]


# (mean, SD over seeds, number of seeds) of the EER of the matching rows (one row per seed)
def eer_of(df, **kw):
    r = pick(df, **kw)
    assert len(r) and r['seed'].is_unique, (kw, len(r))
    e = r['eer'].to_numpy(float)
    sd = e.std(ddof=1) if len(e) > 1 else 0.
    return e.mean(), sd, len(e)


def fmt(m, s, n):
    if n == 1 or s < 0.005:
        return f'{m:.2f}'
    return f'{m:.2f} ± {s:.2f}'


# Filter for the main result row of a method at one bank
def method_rows(df, exp, bank, query='test'):
    if exp.startswith(('E1', 'E2')):
        return dict(exp=exp, rule='fixed_k10', bank=bank, query=query)
    if exp == 'E0_detemb_trainfree':
        return dict(exp=exp, rule='val' if bank == 'b0' else 'support_loo', bank=bank, query=query)
    if exp.startswith('E5'):
        return dict(exp=exp, query=query)
    return dict(exp=exp, bank=bank, query=query, control=None)


def summary(scale):
    return json.loads((RESULTS / scale / 'data_summary.json').read_text())


def detector_eer(scale, variant, query):
    if query == 'val':
        query = f'{variant}_val'
    return summary(scale)['detector_eer'][query]


# Test EER (mean ± SD over seeds) of each method at each bank
def bank_table(df, exps, banks, query='test'):
    out = {}
    for name, exp in exps.items():
        out[name] = {}
        for b in banks:
            sel = method_rows(df, exp, b, query)
            out[name][b] = fmt(*eer_of(df, **sel)) if len(pick(df, **sel)) else ''
    return pd.DataFrame(out).T


# Test EER per bank, LA19 EER at the largest bank, plus LoRA (same parameters, no bank) and the frozen detector
def main_table(df, scale, variant, exps, regime='ood', lora=True):
    banks = {b for b in df.loc[df['regime'] == regime, 'bank'].dropna() if b in BANK_LABEL}
    banks = sorted(banks, key=list(BANK_LABEL).index)
    big = banks[-1]
    t = bank_table(df, exps, banks)
    t['LA19 EER'] = [fmt(*eer_of(df, **method_rows(df, e, big, 'la_eval'))) for e in exps.values()]
    if lora:
        for r in [3, 12]:
            e = f'E5_lora_r{r}_{regime}'
            if len(pick(df, exp=e, query='test')):
                test = fmt(*eer_of(df, exp=e, query='test'))
                la19 = fmt(*eer_of(df, exp=e, query='la_eval'))
                t.loc[f'LoRA rank {r} (same params, no bank)'] = [test] * len(banks) + [la19]
    if scale in SEEDS:
        test = f"{detector_eer(scale, variant, 'test'):.2f}"
        la19 = f"{detector_eer(scale, variant, 'la_eval'):.2f}"
        t.loc['Frozen detector'] = [test] * len(banks) + [la19]
    return t.rename(columns=BANK_LABEL)


# ---------------------------------------------------------------- forgetting

# EER on LA19 eval, new-attack test and A5 dev for each condition (mean ± SD over seeds), and the change in
# LA19 EER against the frozen detector with a 95% interval from resampling LA19 eval speakers (paired bootstrap)
def forgetting(scale, n_boot=1000):
    from metrics import equal_error_rate

    def eer(y, s):
        return 100 * equal_error_rate(y, s)

    f = RESULTS / 'forgetting' / scale
    queries = np.load(f / 'queries.npz')
    Q = ['la_eval', 'test', 'a5_val']
    y = {q: queries[f'y_{q}'] for q in Q}
    spk = queries['spk_la_eval']

    def scores(tag):
        p = f / 'scores' / f'{tag}.npz'
        return np.load(p) if p.exists() else None

    frozen = scores('frozen')
    frozen_eer = {q: eer(y[q], frozen[q]) for q in Q}

    # bootstrap samples: resample speakers, take all their clips
    rng = np.random.default_rng(0)
    speakers = np.unique(spk)
    clips_of = {s: np.flatnonzero(spk == s) for s in speakers}
    boots = [np.concatenate([clips_of[s] for s in rng.choice(speakers, len(speakers))]) for _ in range(n_boot)]

    def mean_sd(a):
        return fmt(a.mean(), a.std(ddof=1) if len(a) > 1 else 0, len(a))

    def row(name, rank, runs):
        e = {q: np.array([eer(y[q], s[q]) for s in runs]) for q in Q}
        diffs = []
        for b in boots:
            run_mean = np.mean([eer(y['la_eval'][b], s['la_eval'][b]) for s in runs])
            diffs.append(run_mean - eer(y['la_eval'][b], frozen['la_eval'][b]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        change = e['la_eval'].mean() - frozen_eer['la_eval']
        return {'method': name, 'rank': rank, 'n': len(runs), 'LA19 eval': mean_sd(e['la_eval']),
                'Δ LA19 [95% CI]': f'{change:+.2f} [{lo:+.2f}, {hi:+.2f}]',
                'new-attack test': mean_sd(e['test']), 'A5 dev': mean_sd(e['a5_val'])}

    rows = [{'method': 'Frozen detector', 'rank': '-', 'n': 1, 'LA19 eval': f"{frozen_eer['la_eval']:.2f}",
             'Δ LA19 [95% CI]': '0', 'new-attack test': f"{frozen_eer['test']:.2f}", 'A5 dev': f"{frozen_eer['a5_val']:.2f}"}]

    retrieval = [('ae_knn_fusion_new', 'AE + kNN fusion, bank without LA19'),
                 ('ae_knn_fusion_new+la19', 'AE + kNN fusion, bank with LA19'),
                 ('trainfree_knn_new', 'Detector emb. + kNN fusion, bank without LA19'),
                 ('trainfree_knn_new+la19', 'Detector emb. + kNN fusion, bank with LA19')]
    for tag, name in retrieval:
        # one file, or one per seed (full-scale AE)
        runs = [scores(tag)] if scores(tag) is not None else [scores(f'{tag}_s{k}') for k in range(3)]
        rows.append(row(name, '-', [s for s in runs if s is not None]))

    lora = [('a5train', 'LoRA: A5 train only'), ('newonly', 'LoRA: new clips only'),
            ('joint', 'LoRA: A5 train + new clips'), ('sequential', 'LoRA: A5 train, then new clips'),
            ('replay', 'LoRA: new clips + LA19 replay')]
    for rank in [12, 3]:
        for cond, name in lora:
            runs = [scores(f'{cond}_r{rank}_s{k}') for k in range(3)]
            runs = [s for s in runs if s is not None]
            if runs:
                rows.append(row(name, rank, runs))
    return pd.DataFrame(rows)


def forgetting_seed_rows(scale):
    rows = _jsonl(RESULTS / 'forgetting' / scale / 'results.jsonl')
    return pd.DataFrame([r for r in rows if r.get('method') == 'lora'])


# ---------------------------------------------------------------- oracle lambda

# One row per (encoder, seed, bank, lambda) with the test EER
def oracle(variant):
    out = []
    for r in _jsonl(RESULTS / 'oracle_lambda' / f'full_{variant}.jsonl'):
        for lam, e in r['eer'].items():
            out.append(dict(encoder=r['encoder'], seed=r['seed'], bank=r['bank'], lam=float(lam), eer=e))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figure

# Okabe-Ito based colours and markers
PALETTE = {'AE + kNN fusion': ('#0072B2', 'o'),
           'Detector emb. + kNN fusion': ('#E69F00', 'P'),
           'AE + cross-attention': ('#CC79A7', 'D'),
           'Detector emb. + cross-attention': ('#009E73', '^'),
           'AE (no decoder) + kNN fusion': ('#56B4E9', 's'),
           'RAD-style, labelled bank': ('#882255', 'v')}


# Test EER vs number of labelled clips per new attack in the bank, settings A and B side by side.
# series: {label: exp}. Error bars are ±1 SD over seeds (full scale).
# LoRA rank 12 and the frozen detector are drawn as reference lines.
def fig_banksize(scale, series, path=None, ylim=None):
    import matplotlib.pyplot as plt
    INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
    plt.rcParams.update({'font.size': 7.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2})
    big = 'ball' if scale == 'full' else 'b500'
    banks = ['b0', 'b5', 'b100', big]
    xticks = ['0', '5', '100', 'all\n(~4,260)' if scale == 'full' else '500']
    titles = ['(a) Trained on ASVspoof 5 train (A01–A08)', '(b) Trained on ASVspoof 2019 LA train']

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, v, title in zip(axes, ['a5', 'la19'], titles):
        df = suite(scale, v)
        x = np.arange(4)

        # reference lines
        det = detector_eer(scale, v, 'test')
        ax.axhline(det, color=INK2, ls=':', lw=1.2, zorder=1)
        lora_mean, lora_sd, n = eer_of(df, exp='E5_lora_r12_ood', query='test')
        if n > 1:
            ax.axhspan(lora_mean - lora_sd, lora_mean + lora_sd, color='#D55E00', alpha=0.12, lw=0, zorder=0)
        ax.axhline(lora_mean, color='#D55E00', ls='--', lw=1.4, zorder=1)
        if v == 'a5':
            ax.text(3.05, det + 0.1, 'frozen detector', color=INK2, fontsize=6.5, va='bottom', ha='right')
            ax.text(3.05, lora_mean + 0.15, 'LoRA, same params', color='#D55E00', fontsize=6.5, va='bottom', ha='right')

        for i, (label, exp) in enumerate(series.items()):
            stats = [eer_of(df, **method_rows(df, exp, b)) for b in banks]
            colour, marker = PALETTE[label]
            offset = (i - (len(series) - 1) / 2) * 0.045   # small shift so points don't overlap
            ax.errorbar(x + offset, [m for m, _, _ in stats], yerr=[s for _, s, _ in stats] if n > 1 else None,
                        color=colour, marker=marker, ms=4.5, lw=1.5, elinewidth=0.9, capsize=1.8, label=label,
                        zorder=3, mec='white', mew=0.5)

        ax.set_xticks(list(x), xticks)
        ax.set_title(title, fontsize=8, color=INK, loc='left')
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.set_xlabel('Labelled clips per new attack in the bank')

    axes[0].set_ylabel('Test EER (%)')
    axes[0].set_ylim(*(ylim or (0, 21 if scale == 'full' else 19)))
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=len(series), frameon=False,
               fontsize=6.8, bbox_to_anchor=(0.5, -0.02), handlelength=2.2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    if path:
        fig.savefig(path, bbox_inches='tight')
    return fig
