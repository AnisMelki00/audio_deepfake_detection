
"""
data.py : tout ce qui fournit les données au modèle.

Parcours d'un exemple :
  ligne du protocole -> fichier audio -> 4 s -> (+ bruit) -> tenseur
Les DataLoaders regroupent ensuite les exemples en batchs.
"""
import glob
import os
import random
import zlib
from collections import Counter

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from config import AUDIO_DIRS, LABEL2ID, MAX_LEN, NOISE_DIR, PROTOCOLS, SEED, SR


# ======================================================================
# 1. PROTOCOLE : quels fichiers, avec quels labels
# ======================================================================
def load_split(split):
    """Lit le protocole CM d'un split -> liste de dicts."""
    samples, missing = [], 0
    with open(PROTOCOLS[split]) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5 or parts[4] not in LABEL2ID:
                continue
            speaker, utt, _, attack, label = parts
            path = f"{AUDIO_DIRS[split]}/{utt}.flac"
            if not os.path.exists(path):
                missing += 1
                continue
            samples.append({"path": path, "label": LABEL2ID[label],
                            "attack": attack, "speaker": speaker, "utt": utt})
    print(f"{split}: {len(samples)} exemples, audio manquant : {missing}")
    return samples


def balanced_subset(samples, spoof_per_attack, seed=SEED):
    """Tous les bonafide + au plus `spoof_per_attack` spoof par attaque."""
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


# ======================================================================
# 2. AUDIO : lire un fichier et le mettre à longueur fixe
# ======================================================================
def load_audio(path):
    """Lit un fichier -> np.float32 mono, sans rééchantillonner."""
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, f"{path} : {sr} Hz au lieu de {SR} Hz"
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


class BackgroundNoise:
    """Bruits chargés une fois en mémoire. Deux modes : aléatoire et fixe."""
    MIN_POWER = 1e-6

    def __init__(self, noise_dir, snr_range=(0.0, 20.0), p=0.8):
        self.files = sorted(glob.glob(f"{noise_dir}/*/*.wav"))
        assert self.files, f"aucun bruit dans {noise_dir}"
        self.noises = [load_audio(f) for f in self.files]
        self.snr_range, self.p = snr_range, p
        print(f"{len(self.files)} bruits chargés depuis {noise_dir}")

    def _draw_noise(self, n, rng):
        """Un bruit et un morceau de longueur n, en évitant les morceaux muets."""
        for _ in range(5):
            noise = self.noises[rng.randrange(len(self.noises))]
            noise = pad_or_crop(noise, n, rng)
            if power(noise) > self.MIN_POWER:
                return noise
        return None

    def random(self, speech):
        """ENTRAÎNEMENT : tout au hasard ; une part (1 - p) reste propre."""
        if random.random() > self.p:
            return speech
        noise = self._draw_noise(len(speech), random)
        if noise is None:
            return speech
        return mix_at_snr(speech, noise, random.uniform(*self.snr_range))

    def fixed(self, speech, key, snr_db, seed=SEED):
        """VALIDATION / TEST : même clé -> toujours le même bruit et le même morceau."""
        rng = random.Random(seed + key)
        noise = self._draw_noise(len(speech), rng)
        if noise is None:
            return speech
        return mix_at_snr(speech, noise, snr_db)


# ======================================================================
# 4. DATASET : assemble tout pour UN exemple
# ======================================================================
class ASVspoofDataset(Dataset):
    """
    mode="train" : découpe au hasard + bruit aléatoire (si noise est donné)
    mode="clean" : découpe au début, pas de bruit
    mode="noisy" : découpe au début + bruit fixe à snr_db
    """

    def __init__(self, samples, mode, noise=None, snr_db=None):
        assert mode in ("train", "clean", "noisy")
        if mode == "noisy":
            assert noise is not None and snr_db is not None
        self.samples, self.mode = samples, mode
        self.noise, self.snr_db = noise, snr_db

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
                x = self.noise.fixed(x, stable_key(s["utt"]), self.snr_db)
        return torch.from_numpy(np.ascontiguousarray(x)), s["label"], s["utt"]


# ======================================================================
# 5. DATALOADERS : des batchs prêts pour l'entraînement
# ======================================================================
def seed_worker(worker_id):
    """Graine différente par worker -> bruits différents dans chaque worker."""
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def get_loaders(batch_size=16, num_workers=2, snr_range=(0.0, 20.0), p=0.8,
                val_snr=10.0, train_spoof_per_attack=None, dev_spoof_per_attack=None):
    """Renvoie (train_loader, dev_clean_loader, dev_noisy_loader)."""
    train, dev = load_split("train"), load_split("dev")
    if train_spoof_per_attack:
        train = balanced_subset(train, train_spoof_per_attack)
    if dev_spoof_per_attack:
        dev = balanced_subset(dev, dev_spoof_per_attack)

    noise_train = BackgroundNoise(f"{NOISE_DIR}/train", snr_range, p)
    noise_val = BackgroundNoise(f"{NOISE_DIR}/val")

    g = torch.Generator()
    g.manual_seed(SEED)
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker)

    train_loader = DataLoader(ASVspoofDataset(train, "train", noise_train),
                              shuffle=True, drop_last=True, generator=g, **common)
    dev_clean_loader = DataLoader(ASVspoofDataset(dev, "clean"), shuffle=False, **common)
    dev_noisy_loader = DataLoader(ASVspoofDataset(dev, "noisy", noise_val, val_snr),
                                  shuffle=False, **common)
    return train_loader, dev_clean_loader, dev_noisy_loader


# ======================================================================
# 6. TEST : seulement avec "python data.py"
# ======================================================================
if __name__ == "__main__":
    import time
    from config import DEV_SPOOF_PER_ATTACK, TRAIN_SPOOF_PER_ATTACK

    train_loader, dev_clean, dev_noisy = get_loaders(
        batch_size=8,
        train_spoof_per_attack=TRAIN_SPOOF_PER_ATTACK,
        dev_spoof_per_attack=DEV_SPOOF_PER_ATTACK)

    print("\ntrain :", Counter(s["attack"] for s in train_loader.dataset.samples))
    print("dev   :", Counter(s["attack"] for s in dev_clean.dataset.samples))

    t = time.time()
    x, y, utt = next(iter(train_loader))
    print(f"\nbatch train : x {tuple(x.shape)} {x.dtype} | y {y.tolist()} "
          f"| {time.time() - t:.1f} s")

    xc, _, u1 = next(iter(dev_clean))
    xn, _, u2 = next(iter(dev_noisy))
    assert u1 == u2, "dev propre et dev bruité doivent avoir les mêmes fichiers"
    snr = 10 * np.log10(power(xc[0].numpy()) / power((xn[0] - xc[0]).numpy()))
    print(f"dev : mêmes fichiers ✓ | SNR mesuré sur le 1er exemple : {snr:.1f} dB")

    xn2, _, _ = next(iter(dev_noisy))
    print("dev bruité identique à chaque passage :", torch.equal(xn, xn2))
