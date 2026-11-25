
"""
test_metrics.py : métriques et figures du TEST à partir des scores de run_test.py.
Pas de modèle, pas de GPU, pas de torch : quelques secondes sur CPU.

Entrées (dans --dir) :
  scores_test.csv : scores écrits par run_test.py
  run_info.json   : expérience, métriques dev du checkpoint, seuil du dev (facultatif)

Métriques :
  - EER par condition (clean / noisy_known / noisy_unknown), toutes attaques,
    attaques connues (vues) et inconnues (jamais vues), avec IC 95 % par bootstrap
  - score_inconnue = moyenne des 3 EER inconnue (même score que pour la sélection sur le dev)
  - EER par attaque, par famille (TTS / VC / hybride), par niveau de SNR,
    par groupe et par classe de bruit
  - au seuil du dev : % de spoofs acceptés (far), % de vraies voix rejetées (frr),
    exactitude équilibrée, et % de spoofs acceptés par attaque
Figures : det_test.png (courbes DET), eer_vs_snr.png
Sorties : un CSV par tableau, summary.json, report.md (dans --out-dir, par défaut --dir)

Rappel : connue = attaque vue à l'entraînement (au test : A16, A19 = mêmes systèmes que A04, A06)
         inconnue = attaque jamais vue (au test : A08–A12, A14, A15, A18)

Comparaison dev / test (dev_vs_test.csv, dev_vs_test.png, en tête de report.md) :
  par défaut avec les métriques dev stockées dans le checkpoint (run_info.json) ;
  avec --dev-json history_<exp>.json (fichier écrit par train.py, .json ou .txt),
  on prend l'epoch du checkpoint, sinon celle au plus petit score_inconnue (--dev-epoch pour forcer).

Utilisation :
  !python test_metrics.py
  -> lit OUT_DIR/test_lora_alpha_4_all_attn_ff/ et cherche history_lora_alpha_4_all_attn_ff
     (.json / .txt) dans /kaggle/input ; sinon --dir <dossier> --dev-json <nom ou chemin>
  (dossier en lecture seule, ex. /kaggle/input/... : ajouter --out-dir <dossier>)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

try:                                     # mêmes réglages que le projet s'il est disponible
    import config as C
    LABEL2ID, SEED = C.LABEL2ID, C.SEED
    SNR_LEVELS, DEV_WEIGHTS = C.SNR_LEVELS, C.DEV_WEIGHTS
    OUT_DIR = C.OUT_DIR
except Exception:                        # script lancé seul, hors du projet
    LABEL2ID, SEED = {"bonafide": 0, "spoof": 1}, 1234
    SNR_LEVELS = [0, 5, 10, 15, 20]
    DEV_WEIGHTS = {"clean": 0.4, "noisy_known": 0.3, "noisy_unknown": 0.3}
    OUT_DIR = "outputs"

DEFAULT_DIR = os.path.join(OUT_DIR, "test_lora_alpha_4_all_attn_ff")
# ---------- historique du dev écrit par train.py : nom (cherché dans /kaggle/input) ou chemin ----------
# Extension facultative (.json, .txt ou aucune). S'il est introuvable : métriques dev du checkpoint.
DEFAULT_DEV_JSON = "history_lora_alpha_4_all_attn_ff"
SEARCH_ROOTS = ["/kaggle/input", "/kaggle/working", "/content"]


def find_history(name_or_path):
    """Chemin existant -> tel quel. Sinon cherche le nom (avec .json, .txt ou sans extension)
    dans SEARCH_ROOTS, sans entrer dans les dossiers audio. None si rien n'est trouvé."""
    if os.path.isfile(name_or_path):
        return name_or_path
    stem = os.path.basename(name_or_path)
    for ext in (".json", ".txt"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    names = {stem, stem + ".json", stem + ".txt"}
    skip = {"flac", "audio", "__MACOSX", "ASVspoof2019_LA_train", "ASVspoof2019_LA_dev",
            "ASVspoof2019_LA_eval"}
    hits = []
    for root_dir in SEARCH_ROOTS:
        for root, dirs, files in os.walk(root_dir):
            dirs[:] = [d for d in dirs if d not in skip]
            hits += [os.path.join(root, f) for f in files if f in names]
    if len(hits) > 1:
        print(f"⚠️  {len(hits)} historiques trouvés, on prend le premier : {hits}")
    return hits[0] if hits else None


def find_scores(folder_name):
    """scores_test.csv dans SEARCH_ROOTS (sortie d'une session précédente ajoutée en input).
    Préfère celui qui est dans un dossier nommé folder_name (ex. test_lora_alpha_4_all_attn_ff)."""
    hits = []
    for root_dir in SEARCH_ROOTS:
        for root, dirs, files in os.walk(root_dir):
            dirs[:] = [d for d in dirs if d not in {"flac", "audio", "__MACOSX"}]
            if "scores_test.csv" in files:
                hits.append(os.path.join(root, "scores_test.csv"))
    hits.sort(key=lambda p: os.path.basename(os.path.dirname(p)) != folder_name)
    if len(hits) > 1:
        print(f"⚠️  {len(hits)} scores_test.csv trouvés, on prend : {hits[0]}")
    return hits[0] if hits else None

BONA = LABEL2ID["bonafide"]
SPOOF = LABEL2ID["spoof"]
CONDITIONS = ("clean", "noisy_known", "noisy_unknown")
NOISY = ("noisy_known", "noisy_unknown")
ATTACK_TYPES = ("connue", "inconnue")


# ======================================================================
# 1. EER
# ======================================================================
def compute_eer(scores, labels, positive_label=BONA):
    """EER en % et seuil : copie exacte de Trainer.compute_eer (train.py),
    pour comparer le test au dev avec la même formule."""
    y = (np.asarray(labels) == positive_label).astype(int)
    if y.min() == y.max():
        return float("nan"), float("nan")
    fpr, tpr, thresholds = roc_curve(y, np.asarray(scores))
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2 * 100), float(thresholds[i])


def eer_of(sub):
    """EER (%) d'un sous-ensemble ; NaN s'il manque une des deux classes."""
    if len(sub) == 0 or sub.label.nunique() < 2:
        return float("nan")
    return compute_eer(sub.score.to_numpy(), sub.label.to_numpy())[0]


def eer_spoof_subset(d, spoof_mask, bona_mask=None):
    """EER bonafide (tous, ou bona_mask) contre les spoofs choisis par spoof_mask."""
    bona = d.label == BONA
    if bona_mask is not None:
        bona &= bona_mask
    return eer_of(d[bona | ((d.label == SPOOF) & spoof_mask)])


# ======================================================================
# 2. TABLEAUX
# ======================================================================
def main_table(df):
    """EER par condition : toutes attaques, connues, inconnues."""
    rows = []
    for cond in CONDITIONS:
        d = df[df.condition == cond]
        rows.append({"condition": cond,
                     "eer_all": eer_of(d),
                     "eer_connue": eer_spoof_subset(d, d.attack_type == "connue"),
                     "eer_inconnue": eer_spoof_subset(d, d.attack_type == "inconnue")})
    return pd.DataFrame(rows).set_index("condition")


def summary_scores(main):
    return {
        # même définition que train.py : moyenne des 3 EER sur attaques inconnues
        "score_inconnue": float(main.eer_inconnue.mean()),
        "score_connue": float(main.eer_connue.mean()),
        "score_weighted": float(sum(w * main.at[c, "eer_all"] for c, w in DEV_WEIGHTS.items())),
    }


def bootstrap_ci(df, n_boot=500, seed=SEED, alpha=0.05):
    """IC 95 % par bootstrap apparié : on retire des FICHIERS (bonafide et spoofs séparément),
    le même tirage sert aux 3 conditions -> IC aussi pour score_inconnue."""
    wide = df.pivot_table(index="utt", columns="condition", values="score")
    meta = df.drop_duplicates("utt").set_index("utt").loc[wide.index]
    labels = meta.label.to_numpy()
    types = meta.attack_type.to_numpy()
    scores = {c: wide[c].to_numpy() for c in CONDITIONS}
    bona_idx = np.flatnonzero(labels == BONA)
    spoof_idx = np.flatnonzero(labels == SPOOF)

    rng = np.random.default_rng(seed)
    draws = {(c, t): [] for c in CONDITIONS for t in ("all",) + ATTACK_TYPES}
    draws["score_inconnue"] = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(bona_idx, len(bona_idx)),
                              rng.choice(spoof_idx, len(spoof_idx))])
        y, ty = labels[idx], types[idx]
        inc = []
        for c in CONDITIONS:
            s = scores[c][idx]
            for t in ("all",) + ATTACK_TYPES:
                keep = np.ones(len(idx), bool) if t == "all" else (ty == "bonafide") | (ty == t)
                e = compute_eer(s[keep], y[keep])[0]
                draws[(c, t)].append(e)
                if t == "inconnue":
                    inc.append(e)
        draws["score_inconnue"].append(np.mean(inc))

    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {k: np.nanpercentile(v, q).tolist() for k, v in draws.items()}


def per_attack_table(df):
    """EER bonafide contre chaque attaque du test, dans chaque condition."""
    rows = []
    spoofs = df[df.label == SPOOF].drop_duplicates("attack")
    for _, a in spoofs.sort_values(["attack_type", "attack"]).iterrows():
        row = {"attack": a.attack, "type": a.attack_type, "family": a.family}
        for cond in CONDITIONS:
            d = df[df.condition == cond]
            row[cond] = eer_spoof_subset(d, d.attack == a.attack)
        row["mean"] = np.mean([row[c] for c in CONDITIONS])
        rows.append(row)
    return pd.DataFrame(rows).set_index("attack")


def per_family_table(df):
    """EER par famille d'attaque (TTS / VC / hybride), séparément connues / inconnues."""
    rows = []
    spoofs = df[df.label == SPOOF]
    for (t, f), g in spoofs.groupby(["attack_type", "family"]):
        row = {"type": t, "family": f, "attacks": ", ".join(sorted(g.attack.unique()))}
        for cond in CONDITIONS:
            d = df[df.condition == cond]
            row[cond] = eer_spoof_subset(d, (d.attack_type == t) & (d.family == f))
        row["mean"] = np.mean([row[c] for c in CONDITIONS])
        rows.append(row)
    return pd.DataFrame(rows).set_index(["type", "family"])


def per_snr_table(df):
    """EER à chaque niveau de SNR : bonafide ET spoofs pris au même SNR.
    La ligne 'clean' sert de référence."""
    rows = []
    clean = df[df.condition == "clean"]
    rows.append({"snr_db": "clean", "n_files": clean.utt.nunique(),
                 **{f"{cond}_{t}": eer_spoof_subset(clean, clean.attack_type == t)
                    for cond in NOISY for t in ATTACK_TYPES}})
    for snr in SNR_LEVELS:
        row = {"snr_db": snr}
        for cond in NOISY:
            d = df[(df.condition == cond) & (df.snr == snr)]
            row["n_files"] = d.utt.nunique()
            for t in ATTACK_TYPES:
                row[f"{cond}_{t}"] = eer_spoof_subset(d, d.attack_type == t)
        rows.append(row)
    return pd.DataFrame(rows).set_index("snr_db")


def per_noise_table(df, key):
    """EER par groupe (key='noise_group') ou par classe (key='noise_class') de bruit.
    Bonafide et spoofs qui ont reçu ce bruit."""
    rows = []
    for cond in NOISY:
        for value, d in df[df.condition == cond].groupby(key):
            rows.append({"condition": cond, key: value, "n_files": len(d),
                         "eer_all": eer_of(d),
                         "eer_connue": eer_spoof_subset(d, d.attack_type == "connue"),
                         "eer_inconnue": eer_spoof_subset(d, d.attack_type == "inconnue")})
    return pd.DataFrame(rows).set_index(["condition", key])


def threshold_table(df, thr):
    """Décisions au seuil fixé sur le dev (score >= seuil -> bonafide).
    far = % de spoofs acceptés comme réels ; frr = % de vraies voix rejetées."""
    rows = []
    for cond in CONDITIONS:
        d = df[df.condition == cond]
        frr = 100 * float((d[d.label == BONA].score < thr).mean())
        for t in ("all",) + ATTACK_TYPES:
            sp = d[d.label == SPOOF] if t == "all" else d[(d.label == SPOOF) & (d.attack_type == t)]
            far = 100 * float((sp.score >= thr).mean())
            rows.append({"condition": cond, "attacks": t, "far": far, "frr": frr,
                         "balanced_accuracy": 100 - (far + frr) / 2})
    return pd.DataFrame(rows).set_index(["condition", "attacks"])


def far_per_attack(df, thr):
    """% de spoofs de chaque attaque acceptés comme réels, au seuil du dev."""
    sp = df[df.label == SPOOF]
    out = (sp.assign(accepted=sp.score >= thr)
           .pivot_table(index=["attack", "attack_type"], columns="condition",
                        values="accepted", aggfunc="mean") * 100)
    return out[list(CONDITIONS)]


def load_dev_metrics(path, epoch=None):
    """Lit history_<exp>.json (liste d'epochs écrite par train.py, ou un seul dict).
    Garde l'epoch du checkpoint si on la connaît, sinon celle au plus petit score_inconnue."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = data if isinstance(data, list) else [data]
    inc_keys = [f"eer_{c}_inconnue" for c in CONDITIONS]
    for r in rows:                       # anciens historiques (séries 1-2) : pas de score_inconnue
        if "score_inconnue" not in r and all(k in r for k in inc_keys):
            r["score_inconnue"] = float(np.mean([r[k] for k in inc_keys]))
    if epoch is not None and any(r.get("epoch") == epoch for r in rows):
        row, how = next(r for r in rows if r.get("epoch") == epoch), "epoch du checkpoint"
    else:
        row, how = min(rows, key=lambda r: r.get("score_inconnue", np.inf)), \
            "plus petit score_inconnue"
    print(f"dev : {os.path.basename(path)} | epoch {row.get('epoch')} ({how}) | "
          f"score_inconnue {row.get('score_inconnue', float('nan')):.3f}")
    return row


def dev_vs_test_table(main, dev):
    """EER du dev et du test côte à côte, par condition et type d'attaque, + les scores.
    gap = test - dev (en points d'EER) ; ratio = test / dev."""
    rows = []
    for c in CONDITIONS:
        for t in ("all",) + ATTACK_TYPES:
            dev_key = f"eer_{c}" if t == "all" else f"eer_{c}_{t}"
            rows.append({"metric": f"{c} · {t}", "dev": dev.get(dev_key, np.nan),
                         "test": main.at[c, f"eer_{t}"]})
    dev_conn = [dev.get(f"eer_{c}_connue", np.nan) for c in CONDITIONS]
    rows += [
        {"metric": "score_inconnue", "dev": dev.get("score_inconnue", np.nan),
         "test": main.eer_inconnue.mean()},
        {"metric": "score_connue", "dev": float(np.mean(dev_conn)), "test": main.eer_connue.mean()},
        {"metric": "score pondéré", "dev": dev.get("score", np.nan),
         "test": sum(w * main.at[c, "eer_all"] for c, w in DEV_WEIGHTS.items())},
    ]
    t = pd.DataFrame(rows).set_index("metric")
    t["gap"] = t.test - t.dev
    t["ratio"] = t.test / t.dev
    return t


# ======================================================================
# 3. FIGURES
# ======================================================================
def plot_dev_vs_test(cmp, path):
    """Barres dev / test pour les 6 EER (3 conditions × attaques connues / inconnues)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [f"{c} · {t}" for t in ATTACK_TYPES for c in CONDITIONS]
    d = cmp.loc[keys]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, d.dev, 0.4, label="dev (attaques A07, A13, A17 pour inconnue)", color="0.65")
    ax.bar(x + 0.2, d.test, 0.4, label="test (attaques A08–A12, A14, A15, A18 pour inconnue)",
           color="tab:red")
    for xi, v in zip(x + 0.2, d.test):
        ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [k.replace(" · ", "\n") for k in keys], fontsize=8)
    ax.axvline(2.5, color="0.8", lw=0.8)
    ax.set_ylabel("EER (%)")
    ax.set_title("EER dev et test : attaques connues (gauche) et inconnues (droite)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_det(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    ticks = np.array([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 40])
    probit = lambda p: norm.ppf(np.clip(p, 1e-4, 1 - 1e-4))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, t in zip(axes, ATTACK_TYPES):
        for cond in CONDITIONS:
            d = df[df.condition == cond]
            d = d[(d.label == BONA) | (d.attack_type == t)]
            fpr, tpr, _ = roc_curve((d.label == BONA).astype(int), d.score)
            ax.plot(probit(fpr), probit(1 - tpr), label=f"{cond} (EER {eer_of(d):.2f} %)")
        ax.plot(norm.ppf(ticks / 100), norm.ppf(ticks / 100), color="0.7", lw=0.8, ls="--")
        ax.set_xticks(norm.ppf(ticks / 100), [f"{v:g}" for v in ticks])
        ax.set_yticks(norm.ppf(ticks / 100), [f"{v:g}" for v in ticks])
        ax.set_xlim(norm.ppf(0.0005), norm.ppf(0.5))
        ax.set_ylim(norm.ppf(0.0005), norm.ppf(0.5))
        ax.set_title(f"Test, attaques {t}s ({'vues' if t == 'connue' else 'jamais vues'})")
        ax.set_xlabel("spoofs acceptés (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("vraies voix rejetées (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_eer_vs_snr(snr_table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = snr_table.drop(index="clean")
    x = t.index.astype(float)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    styles = {"noisy_known": "-", "noisy_unknown": "--"}
    colors = {"connue": "tab:blue", "inconnue": "tab:red"}
    for cond in NOISY:
        for at in ATTACK_TYPES:
            ax.plot(x, t[f"{cond}_{at}"], styles[cond], color=colors[at], marker="o",
                    label=f"{cond}, attaques {at}s")
    for at in ATTACK_TYPES:
        ax.axhline(snr_table.at["clean", f"noisy_known_{at}"], color=colors[at], lw=0.8, ls=":",
                   label=f"clean, attaques {at}s")
    ax.set_xticks(SNR_LEVELS)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("EER (%)")
    ax.set_title("Test : EER selon le SNR")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ======================================================================
# 4. RAPPORT
# ======================================================================
def md(df_, floatfmt=".2f"):
    df_ = df_.copy()
    for c in df_.select_dtypes("integer").columns:      # comptes : sans décimales
        df_[c] = df_[c].astype(str)
    try:
        return df_.to_markdown(floatfmt=floatfmt)
    except ImportError:                                 # tabulate absent
        return df_.round(2).to_string()


def compute_all(df, info, out_dir, n_boot=500, dev=None, dev_source=None):
    """dev = métriques dev à comparer (history_<exp>.json) ; par défaut celles du checkpoint."""
    os.makedirs(out_dir, exist_ok=True)
    exp_name = info.get("exp_name", "?")
    if dev is None:
        dev = info.get("dev_metrics_checkpoint") or {}
        dev_source = "checkpoint (run_info.json)" if dev else None
    thr = (info.get("dev_check") or {}).get("threshold")

    main = main_table(df)
    scores = summary_scores(main)
    for t in ATTACK_TYPES:                              # EER du dev (checkpoint) à côté du test
        main[f"dev_eer_{t}"] = [dev.get(f"eer_{c}_{t}", np.nan) for c in CONDITIONS]

    ci = bootstrap_ci(df, n_boot) if n_boot else {}
    if ci:
        for t in ("all",) + ATTACK_TYPES:
            main[f"eer_{t}_ci95"] = [f"[{ci[(c, t)][0]:.2f}, {ci[(c, t)][1]:.2f}]"
                                     for c in CONDITIONS]
        scores["score_inconnue_ci95"] = ci["score_inconnue"]

    tables = {
        "main": main,
        "per_attack": per_attack_table(df),
        "per_family": per_family_table(df),
        "per_snr": per_snr_table(df),
        "per_noise_group": per_noise_table(df, "noise_group"),
        "per_noise_class": per_noise_table(df, "noise_class"),
    }
    if dev:
        tables["dev_vs_test"] = dev_vs_test_table(main, dev)
    if thr is not None:
        tables["threshold"] = threshold_table(df, thr)
        tables["far_per_attack"] = far_per_attack(df, thr)
    for name, t in tables.items():
        t.to_csv(os.path.join(out_dir, f"{name}.csv"))

    summary = {
        "exp_name": exp_name,
        "checkpoint_epoch": info.get("checkpoint_epoch"),
        "test": {**scores,
                 **{f"eer_{c}_{t}": float(main.at[c, f"eer_{t}"])
                    for c in CONDITIONS for t in ("all",) + ATTACK_TYPES}},
        "dev": {"source": dev_source, "epoch": dev.get("epoch"),
                **{k: dev.get(k) for k in ("score_inconnue", "score", "eer_clean")}},
        "dev_check": info.get("dev_check"),
        "n_files": int(df.utt.nunique()),
        "n_boot": n_boot,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    try:
        plot_det(df, os.path.join(out_dir, "det_test.png"))
        plot_eer_vs_snr(tables["per_snr"], os.path.join(out_dir, "eer_vs_snr.png"))
        if "dev_vs_test" in tables:
            plot_dev_vs_test(tables["dev_vs_test"], os.path.join(out_dir, "dev_vs_test.png"))
    except Exception as e:                  # une figure ratée ne doit pas perdre les métriques
        print(f"figures non générées : {e}")

    ci_txt = (f" (IC 95 % {ci['score_inconnue'][0]:.2f} – {ci['score_inconnue'][1]:.2f})"
              if ci else "")
    dev_si = dev.get("score_inconnue")
    lines = [
        f"# Test — {exp_name}",
        "",
        "score_inconnue (moyenne des 3 EER sur attaques inconnues) : "
        f"**{scores['score_inconnue']:.2f} %**{ci_txt}"
        + (f" | dev : {dev_si:.2f} %" if dev_si is not None else ""),
        f"score_connue : {scores['score_connue']:.2f} % | "
        f"score pondéré (0,4 / 0,3 / 0,3) : {scores['score_weighted']:.2f} %",
        "",
    ]
    if "dev_vs_test" in tables:
        lines += [f"## Dev et test (EER %, gap = test - dev) — dev : {dev_source}"
                  + (f", epoch {dev.get('epoch')}" if dev.get("epoch") is not None else ""),
                  md(tables["dev_vs_test"]), ""]
    lines += [
        "## EER par condition (%)", md(main), "",
        "## EER par attaque (%)", md(tables["per_attack"]), "",
        "## EER par famille d'attaque (%)", md(tables["per_family"]), "",
        "## EER par SNR (%)", md(tables["per_snr"]), "",
        "## EER par groupe de bruit (%)", md(tables["per_noise_group"]), "",
        "## Les 5 classes de bruit les plus difficiles (EER inconnue, %)",
        md(tables["per_noise_class"].sort_values("eer_inconnue", ascending=False).head(5)), "",
    ]
    if thr is not None:
        lines += [f"## Décisions au seuil du dev (seuil = {thr:.4f})",
                  "far = spoofs acceptés comme réels, frr = vraies voix rejetées (%)",
                  md(tables["threshold"]), "",
                  "## Spoofs acceptés par attaque, au seuil du dev (%)",
                  md(tables["far_per_attack"]), ""]
    else:
        lines += ["(pas de seuil du dev dans run_info.json : décisions au seuil non calculées)"]
    report = "\n".join(lines)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"\n✅ résultats dans {out_dir}")
    return summary, tables


# ======================================================================
# 5. MAIN
# ======================================================================
def main():
    p = argparse.ArgumentParser(description="Métriques et figures du test (scores de run_test.py).")
    p.add_argument("--dir", default=DEFAULT_DIR,
                   help="dossier contenant scores_test.csv et run_info.json")
    p.add_argument("--out-dir", default=None,
                   help="où écrire les résultats (par défaut : --dir)")
    p.add_argument("--n-boot", type=int, default=500, help="tirages bootstrap, 0 = pas d'IC")
    p.add_argument("--dev-json", default=DEFAULT_DEV_JSON,
                   help=f"historique du dev, nom ou chemin (par défaut : {DEFAULT_DEV_JSON})")
    p.add_argument("--dev-epoch", type=int, default=None,
                   help="epoch du dev à comparer (par défaut : celle du checkpoint, "
                        "sinon le plus petit score_inconnue)")
    args = p.parse_args()

    scores_csv = os.path.join(args.dir, "scores_test.csv")
    if not os.path.isfile(scores_csv):
        # nouvelle session : la sortie de run_test.py a pu être ajoutée en input (lecture seule)
        found = find_scores(os.path.basename(os.path.normpath(args.dir)))
        if found is None:
            raise FileNotFoundError(f"{scores_csv} introuvable (ni dans {SEARCH_ROOTS}) : "
                                    "lancer d'abord run_test.py")
        print(f"scores trouvés en input : {found}")
        if args.out_dir is None:          # /kaggle/input est en lecture seule
            args.out_dir = args.dir
        args.dir = os.path.dirname(found)
        scores_csv = found
    df = pd.read_csv(scores_csv)
    missing = {"utt", "score", "condition", "label", "attack", "attack_type", "family",
               "snr", "noise_group", "noise_class"} - set(df.columns)
    assert not missing, f"colonnes absentes de scores_test.csv : {missing}"
    print(f"{scores_csv} : {len(df)} lignes | {df.utt.nunique()} fichiers | "
          f"conditions {sorted(df.condition.unique())}")

    info_path = os.path.join(args.dir, "run_info.json")
    info = {}
    if os.path.isfile(info_path):
        with open(info_path) as f:
            info = json.load(f)
    else:
        print("run_info.json absent : pas de comparaison au dev ni de seuil")

    dev, dev_source = None, None
    if args.dev_json:
        found = find_history(args.dev_json)
        if found is None:
            print(f"⚠️  historique du dev {args.dev_json} introuvable : "
                  "comparaison avec les métriques dev du checkpoint")
        args.dev_json = found
    if args.dev_json:
        dev = load_dev_metrics(args.dev_json, args.dev_epoch or info.get("checkpoint_epoch"))
        dev_source = os.path.basename(args.dev_json)

    out_dir = args.out_dir or args.dir
    compute_all(df, info, out_dir, args.n_boot, dev, dev_source)


if __name__ == "__main__":
    main()
