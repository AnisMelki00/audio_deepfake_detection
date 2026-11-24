"""
train.py : entraînement de wav2vec + validation sur 3 conditions
(propre, bruits connus, bruits inconnus), avec attaques connues et inconnues.

Le Trainer reçoit le modèle déjà prêt (LoRA injecté avant, si besoin).
Utilisé par les scripts de lancement (Lora.py, Lora_layers.py, ...).
"""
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
from transformers import get_linear_schedule_with_warmup

import config as C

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
      build_optimizer   -> AdamW, un learning rate par groupe (lora / tête / layer_weights / backbone)
      train_one_epoch   -> une epoch d'apprentissage
      predict           -> scores sur un loader (sans apprentissage)
      compute_eer       -> EER (%) à partir de scores et de labels
      compute_metrics   -> EER par condition et par type d'attaque + score pondéré
      save_metrics      -> écrit l'historique dans history_<exp_name>.json
      save_model        -> sauvegarde le meilleur checkpoint
      load_model        -> recharge un checkpoint
      fit               -> la boucle complète
    """

    def __init__(self, model, train_loader, dev_loaders, device,
                 max_train_steps=None, max_val_batches=None,
                 use_lora=False, exp_name="head"):
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.dev_loaders = dev_loaders               # {"clean": ..., "noisy_known": ..., "noisy_unknown": ...}
        self.max_train_steps = max_train_steps       # limites pour un test rapide (dry run)
        self.max_val_batches = max_val_batches
        self.use_lora = use_lora
        self.exp_name = exp_name

        missing = set(C.DEV_WEIGHTS) - set(dev_loaders)
        assert not missing, f"conditions du score sans loader : {missing}"

        self.use_amp = device == "cuda"              # float16 sur GPU
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.criterion = self.build_loss()
        self.optimizer = self.build_optimizer()

        steps_per_epoch = (min(len(self.train_loader), self.max_train_steps)
                           if self.max_train_steps else len(self.train_loader))
        total_steps = steps_per_epoch * C.EPOCHS
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(C.WARMUP_RATIO * total_steps),   # WARMUP_RATIO est une fraction, ex. 0.1
            num_training_steps=total_steps,
        )

        self.history = []
        self.best_score = math.inf
        os.makedirs(C.OUT_DIR, exist_ok=True)
        self.ckpt_path = os.path.join(C.OUT_DIR, f"best_model_{exp_name}.pt")
        self.history_path = os.path.join(C.OUT_DIR, f"history_{exp_name}.json")

    # ------------------------------------------------------------------
    # 1. Loss et optimiseur
    # ------------------------------------------------------------------
    def build_loss(self):
        """Cross-entropy pondérée : w_c = N / (n_classes * n_c)."""
        labels = [s["label"] for s in self.train_loader.dataset.samples]
        counts = np.bincount(labels, minlength=2)
        assert counts.min() > 0, f"une classe est absente du train : {counts}"
        weights = torch.tensor(len(labels) / (2 * counts), dtype=torch.float32)
        print(f"train : {counts[BONA]} bonafide / {counts[SPOOF]} spoof "
              f"-> poids {[round(w, 3) for w in weights.tolist()]}")
        return nn.CrossEntropyLoss(weight=weights.to(self.device))

    def build_optimizer(self):
        groups = {"lora": [], "head": [], "layer_w": [], "backbone": []}
        lrs = {"lora": C.LR_LORA, "head": C.LR_HEAD,
               "layer_w": C.LR_LAYER_WEIGHTS, "backbone": C.LR_BACKBONE}
        wds = {"lora": C.WEIGHT_DECAY, "head": C.WEIGHT_DECAY,
               "layer_w": 0.0,                    # sinon le weight decay ramène la somme vers l'uniforme
               "backbone": C.WEIGHT_DECAY}

        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if self.use_lora and "lora_" in n:
                groups["lora"].append(p)
            elif "layer_weights" in n:
                groups["layer_w"].append(p)
            elif any(k in n for k in ("projector", "classifier")):
                groups["head"].append(p)
            else:
                groups["backbone"].append(p)

        if self.use_lora:
            assert groups["lora"], "use_lora=True mais aucun paramètre 'lora_' : injecte LoRA d'abord."
            assert not groups["backbone"], (
                f"backbone entraînable en mode LoRA ({sum(p.numel() for p in groups['backbone'])} "
                "paramètres) : il devrait être gelé par PEFT.")

        param_groups = [{"params": ps, "lr": lrs[k], "weight_decay": wds[k], "name": k}
                        for k, ps in groups.items() if ps]
        print("optimizer groups: " + " | ".join(
            f"{k}: {sum(p.numel() for p in ps) / 1e6:.3f}M @ lr {lrs[k]:g}"
            for k, ps in groups.items() if ps))
        return torch.optim.AdamW(param_groups)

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

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits.float(), y)

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), C.GRAD_CLIP)
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= old_scale:      # pas d'avance si le pas a été sauté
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
        scores : grand = ressemble à `positive_label` (ici : bonafide).
        score_inconnue is the score for unseeen audio with known and unknowun noise
        """
        y = (np.asarray(labels) == positive_label).astype(int)
        if y.min() == y.max():                        # une seule classe : EER non défini
            return float("nan"), float("nan")
        fpr, tpr, thresholds = roc_curve(y, np.asarray(scores))
        fnr = 1 - tpr
        i = np.nanargmin(np.abs(fnr - fpr))
        return float((fpr[i] + fnr[i]) / 2 * 100), float(thresholds[i])

    def compute_metrics(self, epoch):
        """EER par condition (clean / noisy_known / noisy_unknown), et dans chaque condition
        par type d'attaque (connue / inconnue). Score pondéré : plus bas = meilleur."""
        m = {}
        for cond, loader in self.dev_loaders.items():
            s, y, utts = self.predict(loader, desc=f"epoch {epoch} [dev {cond}]")
            m[f"eer_{cond}"], _ = self.compute_eer(s, y)

            atype = {d["utt"]: d["attack_type"] for d in loader.dataset.samples}
            types = np.array([atype[u] for u in utts])
            for t in ("connue", "inconnue"):
                keep = (types == "bonafide") | (types == t)  # EER = bonafide vs spoofs de ce type
                m[f"eer_{cond}_{t}"], _ = self.compute_eer(s[keep], y[keep])


        m["score"] = sum(w * m[f"eer_{cond}"] for cond, w in C.DEV_WEIGHTS.items())
        m["score_inconnue"] = (m['eer_clean_inconnue']+ m['eer_noisy_known_inconnue'] + m['eer_noisy_unknown_inconnue'])/3

        return m

    # ------------------------------------------------------------------
    # 5. Sauvegardes
    # ------------------------------------------------------------------
    def save_metrics(self, log):
        """Ajoute une ligne à l'historique et réécrit history_<exp_name>.json."""
        self.history.append(log)
        with open(self.history_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def save_model(self, epoch, metrics):
        """Sauvegarde les poids + les infos utiles pour savoir d'où vient ce checkpoint."""
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "ssl_model": C.SSL_MODEL,
            "use_lora": self.use_lora,
            "exp_name": self.exp_name,
        }, self.ckpt_path)

    def load_model(self, path=None):
        ckpt = torch.load(path or self.ckpt_path, map_location=self.device, weights_only=False)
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

            improved = metrics["score_inconnue"] < self.best_score
            if improved:
                self.best_score = metrics["score_inconnue"]
                self.save_model(epoch, metrics)
                no_progress = 0
            else:
                no_progress += 1

            minutes = (time.time() - t0) / 60
            self.save_metrics({"epoch": epoch, "train_loss": train_loss,
                               **metrics, "minutes": minutes})
            print(f"epoch {epoch:2d} | loss {train_loss:.4f} | "
                  + " | ".join(f"{c} {metrics[f'eer_{c}']:5.2f}% "
                               f"(inc. {metrics[f'eer_{c}_inconnue']:5.2f}%)"
                               for c in self.dev_loaders)
                  + f" | score {metrics['score_inconnue']:5.2f} {'★' if improved else ''}"
                  + f" | {minutes:.1f} min")

            if no_progress >= C.PATIENCE:
                print(f"Arrêt : pas d'amélioration depuis {C.PATIENCE} epochs.")
                break
        print(f"\nMeilleur score : {self.best_score:.2f} -> {self.ckpt_path}")
