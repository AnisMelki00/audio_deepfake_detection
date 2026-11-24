
"""
run_experiments.py : lance une liste d'expériences à la suite (baseline et LoRA).

Chaque expérience repart de XLS-R pré-entraîné, avec le même seed.
Une expérience déjà terminée (son checkpoint existe) est sautée : on peut relancer
le script après une coupure de session Kaggle sans tout refaire.
"""
import gc
import os

import torch
from peft import LoraConfig, get_peft_model

import config as C
from data import get_loaders
from model import SpoofDetector, count_params
from train import Trainer, set_seed

DRY_RUN = False                      # True = test rapide (quelques batchs)

# nom de l'expérience -> None (tête seule) ou réglages LoRA
EXPERIMENTS = {
    "lora_alpha_2_all_attn_ff":  dict(r=4, alpha=2, layers=None, ff=True),
    "lora_alpha_4_all_attn_ff":  dict(r=4, alpha=4, layers=None, ff=True),
    "lora_alpha_16_all_attn_ff": dict(r=4, alpha=16, layers=None, ff=True),
    "lora_alpha_32_all_attn_ff": dict(r=4, alpha=32, layers=None, ff=True),
}


def make_lora_config(r=8, alpha=16, dropout=0.1, layers=None, ff=False):
    targets = ["q_proj", "k_proj", "v_proj", "out_proj"]
    if ff:
        targets += ["intermediate_dense", "output_dense"]
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        layers_to_transform=layers,                       # None = toutes les couches
        layers_pattern="layers" if layers is not None else None,
        modules_to_save=["projector", "classifier"],
        bias="none",
    )


def build_model(lora):
    """XLS-R pré-entraîné + tête neuve ; LoRA injecté si demandé."""
    if lora is None:
        return SpoofDetector(freeze_ssl=True, weighted_layers=True)

    model = SpoofDetector(freeze_ssl=False, weighted_layers=True)   # c'est PEFT qui gèle XLS-R
    model = get_peft_model(model, make_lora_config(**lora))
    for n, p in model.named_parameters():
        if "layer_weights" in n:
            p.requires_grad = True

    found = sorted({int(n.split("layers.")[1].split(".")[0])
                    for n, _ in model.named_parameters() if "lora_A" in n})
    expected = lora["layers"] if lora["layers"] is not None else list(range(len(found)))
    assert found == expected, f"LoRA sur {found}, attendu {expected}"
    return model


os.makedirs(C.OUT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device :", device)

set_seed(C.SEED)
train_loader, dev_loaders = get_loaders(batch_size=C.BATCH_SIZE,
                                        train_spoof_per_attack=C.TRAIN_SPOOF_PER_ATTACK)

for name, lora in EXPERIMENTS.items():
    exp_name = name + ("_dry" if DRY_RUN else "")
    if os.path.exists(os.path.join(C.OUT_DIR, f"best_model_{exp_name}.pt")):
        print(f"⏭️  {exp_name} déjà fait, on passe")
        continue

    print(f"\n{'=' * 70}\n▶️  {exp_name} | {lora}\n{'=' * 70}")
    set_seed(C.SEED)                                      # même départ pour chaque expérience
    model = build_model(lora)
    total, trainable = count_params(model)
    print(f"paramètres : {total / 1e6:.1f} M | entraînables : {trainable / 1e6:.3f} M")

    trainer = Trainer(model, train_loader, dev_loaders, device,
                      max_train_steps=20 if DRY_RUN else None,
                      max_val_batches=5 if DRY_RUN else None,
                      use_lora=lora is not None,
                      exp_name=exp_name)
    trainer.fit()

    del trainer, model                                    # libère le GPU avant la suivante
    gc.collect()
    torch.cuda.empty_cache()
