"""
train.py : entraînement de wav2vec + validation propre / bruitée.

Utilisation (Kaggle) :
  python train.py --dry_run        # test rapide : quelques batchs seulement
  python train.py                  # vrai entraînement
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve
from tqdm.auto import tqdm

import config as C
from data import get_loaders
from model import SpoofDetector, count_params
from transformers import get_linear_schedule_with_warmup
BONA = C.LABEL2ID["bonafide"]
SPOOF = C.LABEL2ID["spoof"]


def set_seed(seed):
    """Même graine partout -> résultats reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    """
    Méthodes :
      build_loss        -> loss pondérée selon la fréquence des classes
      build_optimizer   -> AdamW avec 2 learning rates (wav2vec / tête)
      train_one_epoch   -> une epoch d'apprentissage
      predict           -> scores sur un loader (sans apprentissage)
      compute_eer       -> EER (%) à partir de scores et de labels
      compute_metrics   -> EER propre, EER bruité, score pondéré
      save_metrics      -> écrit l'historique dans history.json
      save_model        -> sauvegarde le meilleur checkpoint
      load_model        -> recharge un checkpoint
      fit               -> la boucle complète (utilise toutes les méthodes)
    """

    def __init__(self, model, train_loader, dev_clean_loader, dev_noisy_loader,
                 device, max_train_steps=None, max_val_batches=None,use_lora=False,exp_name='Base'):
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.dev_loaders = {"clean": dev_clean_loader, "noisy": dev_noisy_loader}
        self.max_train_steps = max_train_steps      # limites pour --dry_run
        self.max_val_batches = max_val_batches
        self.exp_name = exp_name
        self.use_amp = device == "cuda"             # float16 sur GPU
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
                                                       
        self.criterion = self.build_loss()
        self.use_lora = use_lora
        self.optimizer = self.build_optimizer()
                
        steps_per_epoch = min(
            len(self.train_loader),
            self.max_train_steps
        ) if self.max_train_steps else len(self.train_loader)

        total_steps = steps_per_epoch * C.EPOCHS

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(C.WARMUP_STEPS * total_steps),
            num_training_steps=total_steps
        )
        self.history = []
        self.best_score = math.inf
        self.ckpt_path = os.path.join(C.OUT_DIR, "best_model.pt")
        self.history_path = os.path.join(C.OUT_DIR, "history.json")

    # ------------------------------------------------------------------
    # 1. Loss et optimiseur
    # ------------------------------------------------------------------
    def build_loss(self):
        """Cross-entropy pondérée : w_c = N / (n_classes * n_c)."""
        labels = [s["label"] for s in self.train_loader.dataset.samples]
        counts = np.bincount(labels, minlength=2)
        weights = torch.tensor(len(labels) / (2 * counts), dtype=torch.float32)
        print(f"train : {counts[BONA]} bonafide / {counts[SPOOF]} spoof "
              f"-> poids {[round(w, 3) for w in weights.tolist()]}")
        return nn.CrossEntropyLoss(weight=weights.to(self.device))

    def build_optimizer(self, lr_lora=3e-4, lr_head=1e-3,
                   lr_backbone=5e-5, weight_decay=0.01):
        groups = {"lora": [], "head": [], "backbone": []}
        lrs = {"lora": lr_lora, "head": lr_head, "backbone": lr_backbone}

        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if self.use_lora and "lora_" in n:                       # tested first
                groups["lora"].append(p)
            elif any(k in n for k in ("projector", "classifier", "layer_weights")):
                groups["head"].append(p)
            else:
                groups["backbone"].append(p)

        if self.use_lora and not groups["lora"]:
            print("⚠️ use_lora=True but no 'lora_' parameters found — inject LoRA first.")

        param_groups = [{"params": ps, "lr": lrs[k], "name": k}
                        for k, ps in groups.items() if ps]
        print("optimizer groups: " + " | ".join(
            f"{k}: {sum(p.numel() for p in ps)/1e6:.3f}M @ lr {lrs[k]:g}"
            for k, ps in groups.items() if ps))
        return torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    # ------------------------------------------------------------------
    # 2. Entraînement
    # ------------------------------------------------------------------
    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss, n = 0.0, 0
        bar = tqdm(self.train_loader, desc=f"epoch {epoch} [train]", leave=False)
        
       
        for step, (x, y, _) in enumerate(bar):
            if self.max_train_steps and step >= self.max_train_steps:
                break
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            # 1. prédire  2. mesurer l'erreur
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits.float(), y)

            # 3. calculer les gradients  4. corriger les poids
            
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), C.GRAD_CLIP)
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= old_scale:
              self.scheduler.step()

            total_loss += loss.item() * len(y)
            n += len(y)
            bar.set_postfix(loss=f"{total_loss / n:.4f}")
        return total_loss / max(n, 1)

    # ------------------------------------------------------------------
    # 3. Prédiction
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, loader, desc="predict"):
        """Renvoie (scores, labels, noms de fichiers).
        score = logit bonafide - logit spoof : grand = ressemble à une vraie voix."""
        self.model.eval()
        scores, labels, utts = [], [], []
        for b, (x, y, u) in enumerate(tqdm(loader, desc=desc, leave=False)):
            if self.max_val_batches and b >= self.max_val_batches:
                break
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_amp):
                logits = self.model(x.to(self.device, non_blocking=True)).float()
            scores.append((logits[:, BONA] - logits[:, SPOOF]).cpu().numpy())
            labels.append(y.numpy())
            utts += list(u)
        return np.concatenate(scores), np.concatenate(labels), utts

    # ------------------------------------------------------------------
    # 4. Métriques
    # ------------------------------------------------------------------
    @staticmethod
    def compute_eer(scores, labels, positive_label=BONA):
        """EER en % et seuil correspondant.
        scores : grand = ressemble à `positive_label` (ici : bonafide)."""
        y = (np.asarray(labels) == positive_label).astype(int)
        fpr, tpr, thresholds = roc_curve(y, np.asarray(scores))
        fnr = 1 - tpr                                 # vrais positifs ratés
        i = np.nanargmin(np.abs(fnr - fpr))           # là où les deux erreurs se croisent
        return float((fpr[i] + fnr[i]) / 2 * 100), float(thresholds[i])

    def compute_metrics(self, epoch):
        """EER sur dev propre et dev bruité + score pondéré (plus bas = meilleur)."""
        m = {}
        for name, loader in self.dev_loaders.items():
            s, y, _ = self.predict(loader, desc=f"epoch {epoch} [dev {name}]")
            m[f"eer_{name}"], _ = self.compute_eer(s, y)
        m["score"] = C.W_CLEAN * m["eer_clean"] + C.W_NOISY * m["eer_noisy"]
        return m

    # ------------------------------------------------------------------
    # 5. Sauvegardes-
    # ------------------------------------------------------------------
    def save_metrics(self, log):
        """Ajoute une ligne à l'historique et réécrit history.json."""
        self.history.append(log)
        self.history_path = os.path.join(C.OUT_DIR, f"history_{self.exp_name}.json")

        with open(self.history_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def save_model(self, epoch, metrics):
        """Sauvegarde les poids + les infos utiles pour savoir d'où vient ce checkpoint."""
        self.ckpt_path = os.path.join(C.OUT_DIR, f"best_model_{self.exp_name}.pt")
        torch.save({
                        "model": self.model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "scaler": self.scaler.state_dict(),
                        "epoch": epoch,
                        "metrics": metrics,
                        "ssl_model": C.SSL_MODEL
                    }, self.ckpt_path)

    def load_model(self, path=None):
        ckpt = torch.load(path or self.ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        print(f"checkpoint chargé : epoch {ckpt['epoch']} | {ckpt['metrics']}")
        return ckpt

    # ------------------------------------------------------------------
    # 6. Boucle complète
    # ------------------------------------------------------------------
    def fit(self):
        no_progress = 0
        for epoch in range(1, C.EPOCHS + 1):
            t0 = time.time()
            train_loss = self.train_one_epoch(epoch)
            metrics = self.compute_metrics(epoch)

            improved = metrics["score"] < self.best_score
            if improved:
                self.best_score = metrics["score"]
                self.save_model(epoch, metrics)
                no_progress = 0
            else:
                no_progress += 1

            minutes = (time.time() - t0) / 60
            self.save_metrics({"epoch": epoch, "train_loss": train_loss,
                               **metrics, "minutes": minutes})
            print(f"epoch {epoch:2d} | loss {train_loss:.4f} | "
                  f"EER propre {metrics['eer_clean']:5.2f}% | "
                  f"EER bruité {metrics['eer_noisy']:5.2f}% | "
                  f"score {metrics['score']:5.2f} {'★ sauvegardé' if improved else ''} | "
                  f"{minutes:.1f} min")

            if no_progress >= C.PATIENCE:
                print(f"Arrêt : pas d'amélioration depuis {C.PATIENCE} epochs.")
                break
        print(f"\nMeilleur score : {self.best_score:.2f} -> {self.ckpt_path}")

# ======================================================================
# Lancement-
# ======================================================================
