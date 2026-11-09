"""model.py : wav2vec 2.0 (XLS-R) version Hugging Face.

Entrée : audio brut (B, T) venant de data.py (non normalisé)
Sortie : logits (B, 2)  [+ embedding (B, hidden) si return_emb=True]
"""
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from config import LABEL2ID, MAX_LEN, SR, SSL_MODEL


class SpoofDetector(nn.Module):
    def __init__(self, ssl_name=SSL_MODEL, freeze_ssl=False, weighted_layers=False):
        super().__init__()
        # 1. Réglages de préparation de l'audio propres à ce modèle
        self.fe = AutoFeatureExtractor.from_pretrained(ssl_name)
        assert self.fe.sampling_rate == SR, f"le modèle attend {self.fe.sampling_rate} Hz"

        # 2. wav2vec + projection + moyenne sur le temps + classifieur
        self.net = AutoModelForAudioClassification.from_pretrained(
            ssl_name,
            num_labels=len(LABEL2ID),
            label2id=LABEL2ID,
            id2label={v: k for k, v in LABEL2ID.items()},
            use_weighted_layer_sum=weighted_layers,   # combiner toutes les couches ?
        )
        self.net.freeze_feature_encoder()             # on gèle le CNN du début
        if freeze_ssl:
            self.net.freeze_base_model()              # option : tout geler sauf la tête

    def normalize(self, x):
        """Même normalisation que le feature extractor, mais en torch (sur GPU)."""
        if not self.fe.do_normalize:
            return x
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + 1e-7)

    def forward(self, x, return_emb=False):
        out = self.net(input_values=self.normalize(x), output_hidden_states=return_emb)
        if not return_emb:
            return out.logits                                  # (B, 2)
        emb = out.hidden_states[-1].mean(dim=1)                # (B, hidden) pour le RAD
        return out.logits, emb


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ---------- Test : seulement avec "python model.py" ----------
if __name__ == "__main__":
    import numpy as np

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device :", device)

    model = SpoofDetector().to(device)
    print("feature extractor : do_normalize =", model.fe.do_normalize,
          "| sampling_rate =", model.fe.sampling_rate)
    total, trainable = count_params(model)
    print(f"paramètres : {total/1e6:.1f} M au total | {trainable/1e6:.1f} M entraînables")

    # Notre normalisation torch == celle du feature extractor ?
    a = (0.1 * np.random.randn(MAX_LEN)).astype("float32")
    ref = model.fe(a, sampling_rate=SR, return_tensors="pt")["input_values"][0]
    ours = model.normalize(torch.from_numpy(a)[None])[0]
    print("écart normalisation (FE vs torch) :", float((ref - ours).abs().max()))

    x = torch.randn(2, MAX_LEN, device=device)                 # 2 faux audios
    model.eval()
    with torch.no_grad():
        logits, emb = model(x, return_emb=True)
    print("embedding :", tuple(emb.shape))
    print("logits    :", tuple(logits.shape))
    print("probas    :", torch.softmax(logits, dim=1).cpu())
