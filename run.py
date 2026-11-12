
"""run.py : lance l'entraînement (baseline ou LoRA)."""
import os
import torch

import config as C
from data import get_loaders
from model import SpoofDetector, count_params
from train import Trainer, set_seed #apply_lora
import random, numpy as np, torch
from IPython.display import Audio, display
from config import NOISE_DIR, SR
from data import get_loaders, BackgroundNoise, power


DRY_RUN = False                      # True = test rapide
#USE_LORA = C.USE_LORA                # False pour la baseline

os.makedirs(C.OUT_DIR, exist_ok=True)
set_seed(C.SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device :", device)

# 1. Données


train_loader, dev_clean_loader, dev_noisy_loader = get_loaders(
    batch_size=8, train_spoof_per_attack=1000, dev_spoof_per_attack=500)


# 2. Modèle (+ LoRA si demandé, AVANT le Trainer)
model = SpoofDetector(freeze_ssl=C.FREEZE_SSL)
#if USE_LORA:
#    model = apply_lora(model)
total, trainable = count_params(model)
print(f"paramètres : {total/1e6:.1f} M | entraînables : {trainable/1e6:.1f} M")

# 3. Entraînement
trainer = Trainer(model, train_loader, dev_clean_loader, dev_noisy_loader, device,
                  max_train_steps=20 if DRY_RUN else None,
                  max_val_batches=5 if DRY_RUN else None,
                  use_lora = C.USE_LORA)
trainer.fit(epochs=1 if DRY_RUN else C.EPOCHS)
