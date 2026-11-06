"""
Prépare les bruits de fond à partir d'ESC-50 :
- lit ESC-50 (input Kaggle) ou le télécharge s'il est absent
- garde seulement les catégories utiles
- convertit en mono 16 kHz
- sépare en train / val / test selon les folds d'ESC-50

Résultat : NOISE_DIR/{train,val,test}/<catégorie>/<fichier>.wav
"""
import csv
import os
import urllib.request
import zipfile
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from config import ESC50_ROOT, NOISE_DIR, SR

ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"

CATEGORIES = [
    "rain", "thunderstorm", "wind", "water_drops",                    # nature
    "car_horn", "engine", "train", "siren", "helicopter", "airplane",  # ville
]
FOLD_TO_SPLIT = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}


def get_esc50():
    """Dossier ESC-50 : l'input s'il existe, sinon téléchargement depuis GitHub."""
    if ESC50_ROOT is not None:
        print("ESC-50 trouvé :", ESC50_ROOT)
        return ESC50_ROOT
    work = os.path.dirname(NOISE_DIR)
    os.makedirs(work, exist_ok=True)
    zip_path = os.path.join(work, "esc50.zip")
    print("ESC-50 introuvable -> téléchargement (~600 Mo)...")
    urllib.request.urlretrieve(ESC50_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(work)
    os.remove(zip_path)
    return os.path.join(work, "ESC-50-master")


def to_mono_16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def main():
    esc50 = get_esc50()
    counts = {}
    with open(os.path.join(esc50, "meta", "esc50.csv")) as f:
        for row in csv.DictReader(f):
            cat = row["category"]
            if cat not in CATEGORIES:
                continue
            split = FOLD_TO_SPLIT[int(row["fold"])]
            out_dir = os.path.join(NOISE_DIR, split, cat)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, row["filename"])
            if not os.path.exists(out_path):
                x = to_mono_16k(os.path.join(esc50, "audio", row["filename"]))
                sf.write(out_path, x, SR)
            counts[(split, cat)] = counts.get((split, cat), 0) + 1

    print(f"\nBruits prêts dans {NOISE_DIR}")
    print(f"{'catégorie':15s} train  val  test")
    for cat in CATEGORIES:
        print(f"{cat:15s} {counts.get(('train', cat), 0):5d} "
              f"{counts.get(('val', cat), 0):4d} {counts.get(('test', cat), 0):5d}")


if __name__ == "__main__":
    main()
