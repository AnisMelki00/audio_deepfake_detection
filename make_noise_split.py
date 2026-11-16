"""
make_noise_splits.py : découpe ESC-50 en bruits train / dev / test.

Dans chacune des 5 grandes catégories (10 classes), tirage avec un seed fixe :
  5 classes -> train (bruits connus)
  2 classes -> dev   (bruits inconnus)
  3 classes -> test  (bruits inconnus)

Découpage final :
  train : classes connues, folds 1–3
  dev   : classes connues, fold 4 (connus) + classes inconnues du dev, tous les folds
  test  : classes connues, fold 5 (connus) + classes inconnues du test, tous les folds

Sortie (dans OUT_DIR) :
  noise_train.csv, noise_dev.csv, noise_test.csv, noise_classes.csv (rôle de chaque classe)
  colonnes : filename, path, fold, target, category, groupe, type, [active_ratio]

Utilisation sur Kaggle : adapter ESC50_ROOT, puis
  !python make_noise_splits.py
"""
import os

import numpy as np
import pandas as pd
from config import NOISE_SPLIT_DIR
# ---------------------------------------------------------------- paramètres
ESC50_ROOT = "/kaggle/input/datasets/anismelki/esc-50-master/ESC-50-master"   # dossier qui contient audio/ et meta/
OUT_DIR = NOISE_SPLIT_DIR

SEED = 42                          # même seed -> même tirage des classes à chaque exécution
N_TRAIN, N_DEV, N_TEST = 5, 2, 3   # classes par grande catégorie (50 % / 20 % / 30 %)

TRAIN_FOLDS = [1, 2, 3]
DEV_FOLD = 4
TEST_FOLD = 5

# Mesure la part du clip qui n'est pas du silence (lit les 2 000 fichiers, ~1 min).
# Utile pour repérer les clips presque vides avant de calculer un SNR.
CHECK_SILENCE = True
SILENCE_DB = -50.0                 # trame "silencieuse" si son énergie < -50 dB du max
# ---------------------------------------------------------------------------

GROUPES = {0: "animaux", 1: "nature", 2: "humain", 3: "interieur", 4: "exterieur"}


def active_ratio(path, frame=1024, thr_db=SILENCE_DB):
    """Fraction des trames dont l'énergie dépasse thr_db par rapport à la trame la plus forte."""
    import soundfile as sf

    x, _ = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = len(x) // frame
    if n == 0:
        return 0.0
    e = (x[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12
    e_db = 10 * np.log10(e / e.max())
    return float((e_db > thr_db).mean())


def split_classes(seed=SEED):
    """Tire, dans chaque grande catégorie, les classes du train, du dev et du test."""
    assert N_TRAIN + N_DEV + N_TEST == 10
    rng = np.random.default_rng(seed)
    known, dev_unknown, test_unknown = [], [], []
    for g in range(5):
        classes = rng.permutation(np.arange(g * 10, g * 10 + 10)).tolist()
        known += classes[:N_TRAIN]
        dev_unknown += classes[N_TRAIN:N_TRAIN + N_DEV]
        test_unknown += classes[N_TRAIN + N_DEV:]
    return sorted(known), sorted(dev_unknown), sorted(test_unknown)


KNOWN, DEV_UNKNOWN, TEST_UNKNOWN = split_classes()


def main():
    meta = pd.read_csv(os.path.join(ESC50_ROOT, "meta", "esc50.csv"))
    audio_dir = os.path.join(ESC50_ROOT, "audio")
    meta["path"] = meta.filename.map(lambda f: os.path.join(audio_dir, f))
    meta["groupe"] = (meta.target // 10).map(GROUPES)

    missing = meta[~meta.path.map(os.path.exists)]
    assert missing.empty, f"{len(missing)} fichiers audio introuvables, vérifie ESC50_ROOT"

    if CHECK_SILENCE:
        print("Mesure des silences…")
        meta["active_ratio"] = meta.path.map(active_ratio).round(3)

    known = meta.target.isin(KNOWN)
    train = meta[known & meta.fold.isin(TRAIN_FOLDS)].assign(type="connu")
    dev = pd.concat([
        meta[known & (meta.fold == DEV_FOLD)].assign(type="connu"),
        meta[meta.target.isin(DEV_UNKNOWN)].assign(type="inconnu"),
    ])
    test = pd.concat([
        meta[known & (meta.fold == TEST_FOLD)].assign(type="connu"),
        meta[meta.target.isin(TEST_UNKNOWN)].assign(type="inconnu"),
    ])
    splits = {"train": train, "dev": dev, "test": test}

    # ------------------------------------------------------------ vérifications
    assert set(train.target) <= set(KNOWN), "classes inconnues dans le train"
    assert not set(train.target) & set(DEV_UNKNOWN + TEST_UNKNOWN)
    assert not set(DEV_UNKNOWN) & set(TEST_UNKNOWN)
    names = list(splits)
    #-------------------
    meta["source_id"] = meta.filename.str.split("-").str[1]

    train_sources = set(train.source_id)
    dev_sources = set(dev.source_id)

    common_src = train_sources & dev_sources

    print("Sources communes :", common_src)
    #--------------------
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = set(splits[a].filename) & set(splits[b].filename)
            assert not common, f"{len(common)} fichiers communs entre {a} et {b}"
            # un même enregistrement source ne doit pas être coupé entre deux splits
            common_src = set(splits[a].src_file) & set(splits[b].src_file)
            print(common_src,len(common_src))
            print(splits[a].src_file)
            print(splits[b].src_file)

            assert not common_src, f"enregistrements sources communs entre {a} et {b}"

    # ------------------------------------------------------------ sauvegarde
    os.makedirs(OUT_DIR, exist_ok=True)
    cols = ["filename", "path", "fold", "target", "category", "groupe", "type"]
    if CHECK_SILENCE:
        cols.append("active_ratio")

    for name, df in splits.items():
        df = df[cols].sort_values(["type", "target", "filename"]).reset_index(drop=True)
        df.to_csv(os.path.join(OUT_DIR, f"noise_{name}.csv"), index=False)

    # liste des classes de chaque rôle, pour le rapport
    names_of = meta.drop_duplicates("target").set_index("target")
    classes = pd.DataFrame(
        [(t, names_of.at[t, "category"], names_of.at[t, "groupe"], role)
         for role, ts in [("train", KNOWN), ("dev_inconnu", DEV_UNKNOWN), ("test_inconnu", TEST_UNKNOWN)]
         for t in ts],
        columns=["target", "category", "groupe", "role"],
    ).sort_values("target")
    classes.to_csv(os.path.join(OUT_DIR, "noise_classes.csv"), index=False)

    # ------------------------------------------------------------ résumé
    print(f"\nCSV écrits dans {OUT_DIR}\n")
    for role, g in classes.groupby("role", sort=False):
        print(f"{role:12s} : {', '.join(g.category)}")
    print()
    for name, df in splits.items():
        counts = df.type.value_counts().to_dict()
        print(f"{name:5s} : {len(df):4d} fichiers | {df.target.nunique():2d} classes | {counts}")
        for t, g in df.groupby("type"):
            print(f"        {t:8s} groupes : {g.groupe.value_counts().to_dict()}")
    if CHECK_SILENCE:
        print("\nClips à plus de 50 % de silence (active_ratio < 0.5) :")
        for name, df in splits.items():
            print(f"  {name:5s} : {(df.active_ratio < 0.5).sum()} / {len(df)}")
    print("\n✅ découpage valide")


if __name__ == "__main__":
    main()
