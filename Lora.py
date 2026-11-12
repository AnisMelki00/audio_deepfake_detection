# fine tune model with 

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
from peft import LoraConfig, get_peft_model


def make_lora_config(r=8, alpha=16, dropout=0.1, layers=None, ff=False):
    targets = ["q_proj", "k_proj", "v_proj", "out_proj"]
    if ff:
        targets += ["intermediate_dense", "output_dense"]
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        layers_to_transform=layers,              # None = toutes les couches
        layers_pattern="layers" if layers is not None else None,
        bias="none",
    )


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
