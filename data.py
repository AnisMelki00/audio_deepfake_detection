"""
data.py : tout ce qui fournit les données au modèle.

Parcours d'un exemple :
  ligne du CSV -> fichier audio -> 4 s -> (+ bruit) -> tenseur
Les DataLoaders regroupent ensuite les exemples en batchs.

Fichiers lus (créés par make_asvspoof_splits.py et make_noise_splits.py) :
  SPLIT_DIR/asv_{train,dev,test}.csv
  NOISE_SPLIT_DIR/noise_{train,dev,test}.csv   (colonne type : connu / inconnu)

Conditions d'évaluation (dev et test) :
  clean          : sans bruit
  noisy_known    : bruits de types vus à l'entraînement (autres enregistrements)
  noisy_unknown  : bruits de types jamais vus
Pour le dev et le test, tout est figé : un même fichier reçoit toujours le même
bruit, au même endroit, au même SNR (choisi parmi SNR_LEVELS).
"""
import os
import random
import zlib
from collections import Counter
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset

from config import LABEL2ID, MAX_LEN, NOISE_SPLIT_DIR, SEED, SNR_LEVELS, SPLIT_DIR, SR

EVAL_CONDITIONS = ("clean", "noisy_known", "noisy_unknown")


# ======================================================================
# 1. LISTES DE FICHIERS : lues dans les CSV de découpage
# ======================================================================
def load_split(split):
    """Lit SPLIT_DIR/asv_{split}.csv -> liste de dicts."""
    df = pd.read_csv(os.path.join(SPLIT_DIR, f"asv_{split}.csv"))
    exists = df.path.map(os.path.exists)
    if not exists.all():
        print(f"{split}: {(~exists).sum()} fichiers audio introuvables, ignorés")
        df = df[exists]
    samples = [{"path": r.path, "label": LABEL2ID[r.label], "attack": r.attack,
                "attack_type": r.attack_type, "speaker": r.speaker, "utt": r.utt}
               for r in df.itertuples()]
    print(f"{split}: {len(samples)} exemples | "
          f"{dict(Counter(s['attack_type'] for s in samples))}")
    return samples


def balanced_subset(samples, spoof_per_attack, seed=SEED):
    """Tous les bonafide + au plus `spoof_per_attack` spoof par attaque.
    Sert pour le train ; le dev et le test sont déjà réduits dans leurs CSV."""
    rng = random.Random(seed)
    bona = [s for s in samples if s["label"] == LABEL2ID["bonafide"]]
    by_attack = {}
    for s in samples:
        if s["label"] == LABEL2ID["spoof"]:
            by_attack.setdefault(s["attack"], []).append(s)
    spoof = []
    for atk in sorted(by_attack):
        pool = by_attack[atk]
        spoof += rng.sample(pool, min(spoof_per_attack, len(pool)))
    subset = bona + spoof
    rng.shuffle(subset)
    return subset


def noise_files(split, noise_type=None):
    """Chemins des bruits de NOISE_SPLIT_DIR/noise_{split}.csv, filtrés par type."""
    df = pd.read_csv(os.path.join(NOISE_SPLIT_DIR, f"noise_{split}.csv"))
    if noise_type is not None:
        df = df[df.type == noise_type]
    assert len(df), f"aucun bruit '{noise_type}' dans noise_{split}.csv"
    return df.path.tolist()


# ======================================================================
# 2. AUDIO : lire un fichier et le mettre à longueur fixe
# ======================================================================
def load_audio(path):
    """Parole : np.float32 mono, déjà à SR (ASVspoof est en 16 kHz)."""
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, f"{path} : {sr} Hz au lieu de {SR} Hz"
    return x


def load_noise(path):
    """Bruit : np.float32 mono, rééchantillonné à SR (ESC-50 est en 44,1 kHz)."""
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def pad_or_crop(x, n=MAX_LEN, rng=None):
    """Exactement n échantillons.
    Trop long  : coupe au hasard (si rng) ou au début (sinon).
    Trop court : répète le signal (pas de zéros = pas de faux silence)."""
    if len(x) >= n:
        start = rng.randint(0, len(x) - n) if rng is not None else 0
        return x[start:start + n]
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


# ======================================================================
# 3. BRUIT : mélanger un bruit de fond à un SNR donné
# ======================================================================
def power(x):
    return float(np.mean(x ** 2))


def mix_at_snr(speech, noise, snr_db):
    """voix + bruit mis à l'échelle pour obtenir snr_db."""
    scale = np.sqrt(power(speech) / (power(noise) * 10 ** (snr_db / 10)))
    mixed = speech + scale * noise
    peak = np.abs(mixed).max()
    if peak > 0.99:                    # éviter l'écrêtage ; le SNR ne change pas
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def stable_key(text):
    """Nombre entier toujours identique pour un même texte (≠ hash() de Python)."""
    return zlib.crc32(text.encode())


def fixed_snr(utt):
    """SNR figé d'un fichier du dev/test : réparti à parts ≈ égales sur SNR_LEVELS.
    Le même fichier a le même SNR en bruit connu et en bruit inconnu."""
    return SNR_LEVELS[stable_key(utt + "|snr") % len(SNR_LEVELS)]


class BackgroundNoise:
    """Bruits chargés une fois en mémoire. Deux modes : aléatoire et fixe."""
    MIN_POWER = 1e-6

    def __init__(self, files, snr_range=(0.0, 20.0), p=0.8, name=""):
        assert files, "liste de bruits vide"
        self.files = list(files)
        self.noises = [load_noise(f) for f in self.files]
        self.snr_range, self.p = snr_range, p
        print(f"{len(self.files)} bruits chargés ({name})")

    def _draw_noise(self, n, rng):
        """Un bruit et un morceau de longueur n, en évitant les morceaux muets.
        Renvoie (morceau, indice du bruit) ou (None, None)."""
        for _ in range(5):
            idx = rng.randrange(len(self.noises))
            noise = pad_or_crop(self.noises[idx], n, rng)
            if power(noise) > self.MIN_POWER:
                return noise, idx
        return None, None

    def random(self, speech):
        """ENTRAÎNEMENT : tout au hasard ; une part (1 - p) reste propre."""
        if random.random() > self.p:
            return speech
        noise, _ = self._draw_noise(len(speech), random)
        if noise is None:
            return speech
        return mix_at_snr(speech, noise, random.uniform(*self.snr_range))

    def fixed(self, speech, key, snr_db, seed=SEED):
        """VALIDATION / TEST : même clé -> toujours le même bruit et le même morceau."""
        rng = random.Random(seed + key)
        noise, _ = self._draw_noise(len(speech), rng)
        if noise is None:
            return speech
        return mix_at_snr(speech, noise, snr_db)

    def recipe(self, utt, n=MAX_LEN, seed=SEED):
        """Quel bruit un fichier du dev/test reçoit : (fichier de bruit, SNR).
        Sert à documenter le dev/test et à calculer l'EER par SNR."""
        rng = random.Random(seed + stable_key(utt))
        _, idx = self._draw_noise(n, rng)
        return (self.files[idx] if idx is not None else None), fixed_snr(utt)


# ======================================================================
# 4. DATASET : assemble tout pour UN exemple
# ======================================================================
class ASVspoofDataset(Dataset):
    """
    mode="train" : découpe au hasard + bruit aléatoire (si noise est donné)
    mode="clean" : découpe au début, pas de bruit
    mode="noisy" : découpe au début + bruit fixe, au SNR figé du fichier
    """

    def __init__(self, samples, mode, noise=None):
        assert mode in ("train", "clean", "noisy")
        if mode == "noisy":
            assert noise is not None
        self.samples, self.mode, self.noise = samples, mode, noise

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        x = load_audio(s["path"])
        if self.mode == "train":
            x = pad_or_crop(x, MAX_LEN, rng=random)
            if self.noise is not None:
                x = self.noise.random(x)
        else:
            x = pad_or_crop(x, MAX_LEN)
            if self.mode == "noisy":
                x = self.noise.fixed(x, stable_key(s["utt"]), fixed_snr(s["utt"]))
        return torch.from_numpy(np.ascontiguousarray(x)), s["label"], s["utt"]


# ======================================================================
# 5. DATALOADERS : des batchs prêts pour l'entraînement
# ======================================================================
def seed_worker(worker_id):
    """Graine différente par worker -> bruits différents dans chaque worker."""
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def _common(batch_size, num_workers):
    return dict(batch_size=batch_size, num_workers=num_workers,
                pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker)


def eval_loaders(split, batch_size=16, num_workers=2):
    """Les 3 conditions d'évaluation d'un split ('dev' ou 'test') :
    {'clean': ..., 'noisy_known': ..., 'noisy_unknown': ...}."""
    samples = load_split(split)
    noises = {"known": BackgroundNoise(noise_files(split, "connu"), name=f"{split} connus"),
              "unknown": BackgroundNoise(noise_files(split, "inconnu"), name=f"{split} inconnus")}
    common = _common(batch_size, num_workers)
    return {
        "clean": DataLoader(ASVspoofDataset(samples, "clean"), shuffle=False, **common),
        "noisy_known": DataLoader(ASVspoofDataset(samples, "noisy", noises["known"]),
                                  shuffle=False, **common),
        "noisy_unknown": DataLoader(ASVspoofDataset(samples, "noisy", noises["unknown"]),
                                    shuffle=False, **common),
    }


def get_loaders(batch_size=16, num_workers=2, snr_range=(0.0, 20.0), p=0.8,
                train_spoof_per_attack=None):
    """Renvoie (train_loader, dev_loaders), dev_loaders = dict des 3 conditions.
    Le test n'est PAS chargé ici : utiliser eval_loaders("test") à la toute fin."""
    train = load_split("train")
    if train_spoof_per_attack:
        train = balanced_subset(train, train_spoof_per_attack)

    noise_train = BackgroundNoise(noise_files("train"), snr_range, p, name="train")

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(ASVspoofDataset(train, "train", noise_train),
                              shuffle=True, drop_last=True, generator=g,
                              **_common(batch_size, num_workers))
    dev_loaders = eval_loaders("dev", batch_size, num_workers)
    return train_loader, dev_loaders


def export_recipe(split, out_csv):
    """Écrit, pour chaque fichier du split, le bruit reçu et le SNR, dans les 2 conditions
    bruitées. Pour documenter le dev/test et calculer l'EER par SNR ou par type de bruit."""
    samples = load_split(split)
    rows = []
    for noise_type in ("connu", "inconnu"):
        bank = BackgroundNoise(noise_files(split, noise_type), name=f"{split} {noise_type}s")
        for s in samples:
            nf, snr = bank.recipe(s["utt"])
            rows.append({"utt": s["utt"], "label": s["label"], "attack": s["attack"],
                         "attack_type": s["attack_type"], "noise_type": noise_type,
                         "noise_file": os.path.basename(nf) if nf else None, "snr": snr})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


# ======================================================================
# 6. TEST : seulement avec "python data.py"
# ======================================================================
if __name__ == "__main__":
    import time
    from config import OUT_DIR, TRAIN_SPOOF_PER_ATTACK

    train_loader, dev = get_loaders(batch_size=8,
                                    train_spoof_per_attack=TRAIN_SPOOF_PER_ATTACK)

    print("\ntrain :", Counter(s["attack"] for s in train_loader.dataset.samples))
    print("dev   :", Counter(s["attack"] for s in dev["clean"].dataset.samples))

    t = time.time()
    x, y, utt = next(iter(train_loader))
    print(f"\nbatch train : x {tuple(x.shape)} {x.dtype} | y {y.tolist()} "
          f"| {time.time() - t:.1f} s")

    xc, _, u1 = next(iter(dev["clean"]))
    for cond in ("noisy_known", "noisy_unknown"):
        xn, _, u2 = next(iter(dev[cond]))
        assert u1 == u2, "toutes les conditions du dev doivent avoir les mêmes fichiers"
        snr = 10 * np.log10(power(xc[0].numpy()) / power((xn[0] - xc[0]).numpy()))
        xn2, _, _ = next(iter(dev[cond]))
        print(f"{cond:13s} : SNR visé {fixed_snr(u1[0])} dB, mesuré {snr:.1f} dB | "
              f"identique à chaque passage : {torch.equal(xn, xn2)}")

    os.makedirs(OUT_DIR, exist_ok=True)
    rec = export_recipe("dev", os.path.join(OUT_DIR, "dev_noisy_recipe.csv"))
    print("\nrépartition des SNR (dev) :")
    print(pd.crosstab(rec.label, rec.snr, normalize="index").round(2))
