
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm

import config as C
from data import ASVspoofDataset, eval_loaders, load_split
from model import SpoofDetector, count_params
from train import Trainer, set_seed
from transformers import AutoFeatureExtractor,AutoModelForAudioClassification

# ---------- checkpoint à évaluer : un nom de fichier (cherché dans /kaggle/input) ou un chemin ----------
DEFAULT_CKPT = "best_model_lora_alpha_4_all_attn_ff.pt"
SEARCH_ROOTS = ["/kaggle/input", "/kaggle/working", "/content"]
N_LAYERS = 24   # XLS-R 300M
out_dir= "/kaggle/working/outputs"

def find_checkpoint(name_or_path):
    """Chemin existant -> tel quel. Sinon cherche ce nom de fichier (.pt ajouté si absent)
    dans SEARCH_ROOTS, sans entrer dans les dossiers audio des datasets."""
    if os.path.isfile(name_or_path):
        return name_or_path
    name = os.path.basename(name_or_path)
    name = name if name.endswith(".pt") else name + ".pt"
    skip = {"flac", "audio", "__MACOSX", "ASVspoof2019_LA_train", "ASVspoof2019_LA_dev",
            "ASVspoof2019_LA_eval"}
    hits = []
    for root_dir in SEARCH_ROOTS:
        for root, dirs, files in os.walk(root_dir):
            dirs[:] = [d for d in dirs if d not in skip]
            if name in files:
                hits.append(os.path.join(root, name))
    if not hits:
        raise FileNotFoundError(f"{name} introuvable dans {SEARCH_ROOTS} : "
                                "vérifier que le modèle est ajouté en input, ou passer --ckpt <chemin>")
    if len(hits) > 1:
        print(f"⚠️  {len(hits)} fichiers {name} trouvés, on prend le premier : {hits}")
    return hits[0]


# ---------- réglages LoRA du modèle évalué (meilleur modèle : lora_alpha_4_all_attn_ff) ----------
# alpha n'est PAS stocké dans le checkpoint : il doit être identique à l'entraînement,
# sinon les poids se chargent sans erreur mais les prédictions sont fausses.
LORA = dict(r=4, alpha=4, layers=None, ff=True)
MAX_LEN = 64000

# ======================================================================
# 1. MODÈLE : reconstruction + chargement du checkpoint
# ======================================================================
def make_lora_config(r=8, alpha=16, dropout=0.1, layers=None, ff=False):
    """Identique à run_experiment_serie*.py (mêmes modules = mêmes clés de poids)."""
    targets = ["q_proj", "k_proj", "v_proj", "out_proj"]
    if ff:
        targets += ["intermediate_dense", "output_dense"]
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        layers_to_transform=layers,
        layers_pattern="layers" if layers is not None else None,
        modules_to_save=["projector", "classifier"],
        bias="none",
    )


def build_model(lora):
    if lora is None:
        return SpoofDetector(freeze_ssl=True, weighted_layers=True)
    model = SpoofDetector(freeze_ssl=False, weighted_layers=True)
    return get_peft_model(model, make_lora_config(**lora))


def lora_from_state(state):
    """Ce qu'on peut lire dans les poids : rang, couches, présence du feed-forward.
    (alpha ne peut pas être lu.) None si le checkpoint n'a pas de LoRA."""
    keys = [k for k in state if "lora_A" in k and k.endswith("weight")]
    if not keys:
        return None
    return dict(
        r=int(state[keys[0]].shape[0]),
        layers=sorted({int(k.split("layers.")[1].split(".")[0]) for k in keys}),
        ff=any("intermediate_dense" in k for k in keys),
    )


def check_lora(lora, state):
    """Vérifie que LORA correspond aux poids du checkpoint (rang, couches, feed-forward)."""
    found = lora_from_state(state)
    if found is None:
        raise ValueError("le checkpoint ne contient pas de poids LoRA")
    layers = lora["layers"] if lora["layers"] is not None else list(range(N_LAYERS))
    if (found["r"], found["layers"], found["ff"]) != (lora["r"], layers, lora["ff"]):
        raise ValueError(f"LORA = {lora} ne correspond pas aux poids du checkpoint : {found}")


def load_model(ckpt, exp_name, device, lora=LORA):
    """ckpt = dict lu par torch.load. Renvoie (modèle prêt en mode eval, réglages LoRA)."""
    if ckpt.get("ssl_model", C.SSL_MODEL) != C.SSL_MODEL:
        raise ValueError(f"checkpoint entraîné sur {ckpt['ssl_model']}, config = {C.SSL_MODEL}")
    check_lora(lora, ckpt["model"])

    set_seed(C.SEED)
    model = build_model(lora)
    model.load_state_dict(ckpt["model"], strict=True)   # strict : la moindre clé manquante = erreur
    model.to(device).eval()

    return model, lora



# ======================================================================
# 3. MAIN
# ======================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Scores d'un checkpoint sur le test.")
    p.add_argument("--ckpt", default=DEFAULT_CKPT,
                   help=f"nom ou chemin du checkpoint (par défaut : {DEFAULT_CKPT})")
    p.add_argument("--exp-name", default=None,
                   help="nom de l'expérience (par défaut : celui stocké dans le checkpoint)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=C.NUM_WORKERS)
    p.add_argument("--out-dir", default=None, help="par défaut : OUT_DIR/test_<exp_name>")
    p.add_argument("--no-dev-check", action="store_true",
                   help="ne pas repasser sur le dev (pas de seuil ni de contrôle)")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device :", device)
    if device == "cpu":
        print("⚠️  pas de GPU : le passage sur le test prendra plusieurs heures.")

    args.ckpt = find_checkpoint(args.ckpt)
    print("checkpoint :", args.ckpt)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    exp_name = (args.exp_name or ckpt.get("exp_name")
                or os.path.basename(args.ckpt)[len("best_model_"):-3])
    out_dir = args.out_dir or os.path.join(C.OUT_DIR, f"test_{exp_name}")
    os.makedirs(out_dir, exist_ok=True)

    model, lora = load_model(ckpt, exp_name, device)
    merged = model.merge_and_unload()
    np.random.seed(C.SEED)
    TENSOR = np.random.rand(MAX_LEN).astype(np.float32)
    
    with torch.no_grad():
        merged.eval().to(device)
        logit1 = merged(torch.from_numpy(TENSOR).unsqueeze(0).to(device))
    merged.net.save_pretrained(C.OUT_DIR)
    AutoFeatureExtractor.from_pretrained(C.SSL_MODEL).save_pretrained(C.OUT_DIR)
    MODEL_DIR = "/kaggle/input/datasets/anismelki/merged/outputs/"
    model = AutoModelForAudioClassification.from_pretrained(MODEL_DIR)
    model.eval().to(device)
    fe = AutoFeatureExtractor.from_pretrained(MODEL_DIR)
    tensor = fe(TENSOR, sampling_rate = 16000,return_tensors="pt").input_values.to(device)
    print(tensor.shape)
    with torch.no_grad():
      logit2 = model(input_values = tensor)
    print((logit1 - logit2.logits).abs().max().item())



if __name__ == "__main__":
    main()

