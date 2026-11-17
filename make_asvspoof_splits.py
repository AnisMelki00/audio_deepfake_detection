
"""
make_asvspoof_splits.py : découpe ASVspoof 2019 LA en train / dev / test,
avec des attaques connues et inconnues dans le dev et le test.

Découpage :
  train : train 2019 complet (bonafide + A01–A06)
  dev   : dev 2019 (bonafide + A01–A06, attaques connues)
          + eval 2019, locuteurs du dev : bonafide + A07, A13, A17 (attaques inconnues)
  test  : eval 2019, locuteurs du test : bonafide
          + A16, A19 (connues : mêmes systèmes que A04, A06)
          + A08–A12, A14, A15, A18 (inconnues)

Les locuteurs de l'eval sont répartis entre dev et test (≈30 % / 70 %) :
aucun locuteur n'apparaît dans les deux.

Sortie (dans OUT_DIR) : asv_train.csv, asv_dev.csv, asv_test.csv
  colonnes : speaker, utt, path, attack, label, attack_type, family, source

Utilisation sur Kaggle : adapter ASV_ROOT, puis
  !python make_asvspoof_splits.py
"""
import glob
import os

import numpy as np
import pandas as pd
from config import SPLIT_DIR
# ---------------------------------------------------------------- paramètres
ASV_ROOT = "/kaggle/input/datasets/awsaf49/asvpoof-2019-dataset/LA/LA"   # dossier qui contient les protocoles et les flac
OUT_DIR = SPLIT_DIR
SEED = 42

DEV_UNKNOWN = ["A07", "A13", "A17"]                                  # 1 TTS, 1 hybride, 1 VC
TEST_KNOWN = ["A16", "A19"]                                          # = A04, A06
TEST_UNKNOWN = ["A08", "A09", "A10", "A11", "A12", "A14", "A15", "A18"]
DEV_SPEAKER_RATIO = 0.3                                              # part des locuteurs de l'eval pour le dev

# Nombre max de spoofs gardés par attaque (None = tout garder).
# Le dev et le test sont figés ici ; le train peut encore être sous-échantillonné par get_loaders.
TRAIN_SPOOF_PER_ATTACK = None
DEV_SPOOF_PER_ATTACK = 500
TEST_SPOOF_PER_ATTACK = 1000

CHECK_FILES = True                                                   # vérifie que chaque .flac existe
# ---------------------------------------------------------------------------

FAMILY = {
    **{f"A{i:02d}": "TTS" for i in [1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 16]},
    **{f"A{i:02d}": "VC" for i in [5, 6, 17, 18, 19]},
    **{f"A{i:02d}": "hybride" for i in [13, 14, 15]},
}
TRAIN_ATTACKS = [f"A{i:02d}" for i in range(1, 7)]


def find_one(pattern):
    hits = glob.glob(os.path.join(ASV_ROOT, "**", pattern), recursive=True)
    assert hits, f"introuvable sous {ASV_ROOT} : {pattern}"
    return hits[0]


def read_protocol(part):
    """part = 'train' | 'dev' | 'eval'. Format : speaker utt - attack label."""
    name = {"train": "train.trn", "dev": "dev.trl", "eval": "eval.trl"}[part]
    proto = find_one(f"ASVspoof2019.LA.cm.{name}.txt")
    df = pd.read_csv(proto, sep=r"\s+", header=None,
                     names=["speaker", "utt", "_", "attack", "label"]).drop(columns="_")
    flac_dir = os.path.dirname(find_one(f"ASVspoof2019_LA_{part}/flac/{df.utt.iloc[0]}.flac"))
    df["path"] = df.utt.map(lambda u: os.path.join(flac_dir, f"{u}.flac"))
    df["source"] = part
    df["family"] = df.attack.map(FAMILY).fillna("-")
    return df


def cap_per_attack(df, n, seed):
    """Garde au plus n spoofs par attaque (tirage fixe) et tous les bonafide."""
    if n is None:
        return df
    bona = df[df.label == "bonafide"]
    spoof = (df[df.label == "spoof"]
             .sample(frac=1, random_state=seed)      # mélange fixe
             .groupby("attack").head(n))             # puis les n premiers de chaque attaque
    return pd.concat([bona, spoof])


def attack_type(df, known):
    return np.where(df.label == "bonafide", "bonafide",
                    np.where(df.attack.isin(known), "connue", "inconnue"))


def main():
    tr, dv, ev = read_protocol("train"), read_protocol("dev"), read_protocol("eval")

    # --- train : train 2019 complet
    train = cap_per_attack(tr, TRAIN_SPOOF_PER_ATTACK, SEED)
    train["attack_type"] = attack_type(train, TRAIN_ATTACKS)

    # --- répartition des locuteurs de l'eval entre dev et test
    rng = np.random.default_rng(SEED)
    speakers = rng.permutation(sorted(ev.speaker.unique())).tolist()
    n_dev = int(round(DEV_SPEAKER_RATIO * len(speakers)))
    dev_spk, test_spk = set(speakers[:n_dev]), set(speakers[n_dev:])

    # --- dev : dev 2019 (connues) + eval, locuteurs du dev (inconnues)
    ev_dev = ev[ev.speaker.isin(dev_spk) & ((ev.label == "bonafide") | ev.attack.isin(DEV_UNKNOWN))]
    dev = pd.concat([dv, ev_dev])
    dev = cap_per_attack(dev, DEV_SPOOF_PER_ATTACK, SEED)
    dev["attack_type"] = attack_type(dev, TRAIN_ATTACKS)

    # --- test : eval, locuteurs du test
    test = ev[ev.speaker.isin(test_spk)
              & ((ev.label == "bonafide") | ev.attack.isin(TEST_KNOWN + TEST_UNKNOWN))]
    test = cap_per_attack(test, TEST_SPOOF_PER_ATTACK, SEED)
    test["attack_type"] = attack_type(test, TEST_KNOWN)

    splits = {"train": train, "dev": dev, "test": test}

    # ------------------------------------------------------------ vérifications
    assert set(train.attack) - {"-"} <= set(TRAIN_ATTACKS)
    assert not set(dev.attack) & set(TEST_KNOWN + TEST_UNKNOWN), "attaque du test dans le dev"
    assert not set(test.attack) & set(DEV_UNKNOWN), "attaque inconnue du dev dans le test"
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(splits[a].utt) & set(splits[b].utt), f"fichiers communs {a}/{b}"
            assert not set(splits[a].speaker) & set(splits[b].speaker), f"locuteurs communs {a}/{b}"
    if CHECK_FILES:
        for name, df in splits.items():
            missing = df[~df.path.map(os.path.exists)]
            assert missing.empty, f"{name} : {len(missing)} .flac introuvables (ex. {missing.path.iloc[0]})"

    # ------------------------------------------------------------ sauvegarde
    os.makedirs(OUT_DIR, exist_ok=True)
    cols = ["speaker", "utt", "path", "attack", "label", "attack_type", "family", "source"]
    for name, df in splits.items():
        df = df[cols].sort_values(["label", "attack", "utt"]).reset_index(drop=True)
        df.to_csv(os.path.join(OUT_DIR, f"asv_{name}.csv"), index=False)

    # ------------------------------------------------------------ résumé
    print(f"CSV écrits dans {OUT_DIR}")
    print(f"locuteurs de l'eval : {len(dev_spk)} pour le dev, {len(test_spk)} pour le test\n")
    for name, df in splits.items():
        print(f"{name} : {len(df)} fichiers | {df.speaker.nunique()} locuteurs")
        summary = df.groupby(["attack_type", "attack"]).size().rename("n").reset_index()
        for t, g in summary.groupby("attack_type"):
            detail = ", ".join(f"{a}:{n}" for a, n in zip(g.attack, g.n))
            print(f"   {t:9s} {g.n.sum():6d}  ({detail})")
        print()
    print("✅ découpage valide")


if __name__ == "__main__":
    main()
