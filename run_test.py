"""
run_test.py : passe le modèle sur le TEST et enregistre les scores (GPU conseillé).

Étapes :
  1. reconstruit le modèle comme à l'entraînement (XLS-R + tête, LoRA si besoin)
     et recharge le checkpoint
  2. contrôle sur le dev propre : recalcule l'EER et le compare à celui du checkpoint
     (vérifie le rechargement) et fixe le seuil de décision (seuil EER du dev)
  3. score les 15 044 fichiers du test dans les 3 conditions (clean / noisy_known / noisy_unknown)

Sorties (OUT_DIR/test_<exp_name>/) :
  scores_test.csv : une ligne par (fichier, condition) : utt, score, condition, label, attack,
                    attack_type, family, speaker, + pour les conditions bruitées :
                    noise_file, noise_class, noise_group, snr
  run_info.json   : expérience, checkpoint, epoch, réglages LoRA, métriques dev du checkpoint,
                    contrôle du dev (EER recalculé, seuil)
Les métriques et figures sont faites ensuite par test_metrics.py (CPU suffit).

Utilisation (Kaggle / Colab), après make_asvspoof_splits.py et make_noise_split.py :
  !python run_test.py                     -> cherche best_model_lora_alpha_4_all_attn_ff.pt
                                             dans /kaggle/input (modèle ajouté en input)
  !python run_test.py --ckpt <nom ou chemin> -> un autre checkpoint, sans modifier le code
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import config as C
from data import ASVspoofDataset, eval_loaders, load_split
from model import SpoofDetector, count_params
from train import Trainer, set_seed

# ---------- checkpoint à évaluer : un nom de fichier (cherché dans /kaggle/input) ou un chemin ----------
DEFAULT_CKPT = "best_model_lora_alpha_4_all_attn_ff.pt"
SEARCH_ROOTS = ["/kaggle/input", "/kaggle/working", "/content"]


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

BONA = C.LABEL2ID["bonafide"]
SPOOF = C.LABEL2ID["spoof"]
CONDITIONS = ("clean", "noisy_known", "noisy_unknown")
NOISY = ("noisy_known", "noisy_unknown")
N_LAYERS = 24   # XLS-R 300M

# ---------- réglages LoRA du modèle évalué (meilleur modèle : lora_alpha_4_all_attn_ff) ----------
# alpha n'est PAS stocké dans le checkpoint : il doit être identique à l'entraînement,
# sinon les poids se chargent sans erreur mais les prédictions sont fausses.
LORA = dict(r=4, alpha=4, layers=None, ff=True)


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

    total, _ = count_params(model)
    print(f"  expérience {exp_name} | LoRA {lora} | epoch {ckpt.get('epoch')} | "
          f"{total / 1e6:.1f} M paramètres")
    dev = ckpt.get("metrics", {})
    if dev:
        print("  dev (checkpoint) : " + " | ".join(
            f"{k} {dev[k]:.3f}" for k in ("eer_clean", "score", "score_inconnue") if k in dev))
    return model, lora


# ======================================================================
# 2. PRÉDICTION
# ======================================================================
@torch.no_grad()
def predict(model, loader, device, desc):
    """score = logit bonafide - logit spoof (grand = voix réelle), comme dans train.py."""
    model.eval()
    use_amp = device == "cuda"
    scores, labels, utts = [], [], []
    for x, y, u in tqdm(loader, desc=desc, leave=False):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x.to(device, non_blocking=True)).float()
        scores.append((logits[:, BONA] - logits[:, SPOOF]).cpu().numpy())
        labels.append(y.numpy())
        utts += list(u)
    return np.concatenate(scores), np.concatenate(labels), utts


def dev_check(model, device, batch_size, num_workers, ckpt):
    """EER du dev propre : contrôle du rechargement + seuil de décision pour le test."""
    samples = load_split("dev")
    loader = DataLoader(ASVspoofDataset(samples, "clean"), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers,
                        pin_memory=torch.cuda.is_available())
    s, y, _ = predict(model, loader, device, "dev clean (contrôle)")
    eer, thr = Trainer.compute_eer(s, y)
    ref = ckpt.get("metrics", {}).get("eer_clean")
    print(f"dev clean recalculé : EER {eer:.3f} %"
          + (f" | checkpoint : {ref:.3f} %" if ref is not None else "")
          + f" | seuil EER = {thr:.4f}")
    if ref is not None and abs(eer - ref) > 0.1:
        print("⚠️  écart > 0,1 point avec le checkpoint : vérifier alpha / les couches LoRA "
              "et que les CSV de découpage n'ont pas changé.")
    return {"dev_eer_clean_recomputed": eer, "dev_eer_clean_checkpoint": ref,
            "threshold": thr}


def score_test(model, device, batch_size, num_workers):
    """Score du test dans les 3 conditions -> DataFrame long, une ligne par (fichier, condition),
    avec le bruit reçu (fichier, classe, groupe) et le SNR pour les conditions bruitées."""
    loaders = eval_loaders("test", batch_size, num_workers)

    meta = pd.DataFrame(loaders["clean"].dataset.samples).drop(columns=["path"])
    fam = pd.read_csv(os.path.join(C.SPLIT_DIR, "asv_test.csv"), usecols=["utt", "family"])
    meta = meta.merge(fam, on="utt", how="left")
    noise_meta = (pd.read_csv(os.path.join(C.NOISE_SPLIT_DIR, "noise_test.csv"))
                  .set_index("path")[["category", "groupe"]])

    parts = []
    for cond in CONDITIONS:
        loader = loaders[cond]
        t0 = time.time()
        s, _, utts = predict(model, loader, device, f"test {cond}")
        part = pd.DataFrame({"utt": utts, "score": s, "condition": cond})
        if cond in NOISY:
            bank = loader.dataset.noise
            recipe = [bank.recipe(u) for u in utts]          # même tirage que ASVspoofDataset
            part["noise_file"] = [r[0] for r in recipe]
            part["snr"] = [r[1] for r in recipe]
            part["noise_class"] = part.noise_file.map(noise_meta["category"])
            part["noise_group"] = part.noise_file.map(noise_meta["groupe"])
            part["noise_file"] = part.noise_file.map(lambda p: os.path.basename(p) if p else None)
        parts.append(part)
        print(f"test {cond:13s} : {len(part)} fichiers | {(time.time() - t0) / 60:.1f} min")

    df = pd.concat(parts, ignore_index=True).merge(meta, on="utt", how="left")
    assert df.label.notna().all(), "fichiers du test sans métadonnées"
    return df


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
    info = {
        "exp_name": exp_name,
        "checkpoint": args.ckpt,
        "checkpoint_epoch": ckpt.get("epoch"),
        "lora": lora,
        "dev_metrics_checkpoint": ckpt.get("metrics", {}),
        "dev_check": None,
    }
    del ckpt                                            # libère la RAM (poids + optimiseur)

    if not args.no_dev_check:
        info["dev_check"] = dev_check(model, device, args.batch_size, args.num_workers,
                                      {"metrics": info["dev_metrics_checkpoint"]})

    df = score_test(model, device, args.batch_size, args.num_workers)
    scores_csv = os.path.join(out_dir, "scores_test.csv")
    df.to_csv(scores_csv, index=False)
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=float)

    print(f"\n✅ {len(df)} lignes -> {scores_csv}")
    print(f"   métriques et figures : !python test_metrics.py --dir {out_dir}")


if __name__ == "__main__":
    main()

