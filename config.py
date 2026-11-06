"""Configuration centrale du projet : chemins + paramètres."""
import glob
import os

# ---------- 1. Détection de l'environnement ----------
# ---------- 1. Détection de l'environnement ----------
# KAGGLE_KERNEL_RUN_TYPE n'existe que dans les notebooks Kaggle
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
ENV = "kaggle" if ON_KAGGLE else "colab"
# ---------- 2. Trouver la racine LA automatiquement ----------
def find_la_root(search_dir):
    hits = glob.glob(f"{search_dir}/**/ASVspoof2019.LA.cm.train.trn.txt", recursive=True)
    if not hits:
        return None
    proto_dir = os.path.dirname(hits[0])     # .../ASVspoof2019_LA_cm_protocols
    return os.path.dirname(proto_dir)        # .../LA


if ON_KAGGLE:
    LA_ROOT = find_la_root("/kaggle/input")
    OUT_DIR = "/kaggle/working/outputs"      # checkpoints, scores, embeddings
    NOISE_DIR = "/kaggle/working/noises"     # bruits organisés (étape suivante)
else:
    LA_ROOT = find_la_root("/content/LA_sample")   # petit échantillon pour tester
    OUT_DIR = "/content/outputs"
    NOISE_DIR = "/content/noises"

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 3. Chemins ASVspoof ----------
PROTO_DIR = f"{LA_ROOT}/ASVspoof2019_LA_cm_protocols" if LA_ROOT else None
PROTOCOLS = {
    "train": f"{PROTO_DIR}/ASVspoof2019.LA.cm.train.trn.txt",
    "dev":   f"{PROTO_DIR}/ASVspoof2019.LA.cm.dev.trl.txt",
    "eval":  f"{PROTO_DIR}/ASVspoof2019.LA.cm.eval.trl.txt",
}
AUDIO_DIRS = {s: f"{LA_ROOT}/ASVspoof2019_LA_{s}/flac" for s in ["train", "dev", "eval"]}

# ---------- 4. Paramètres audio ----------
SR = 16000          # fréquence d'échantillonnage
MAX_LEN = 64600     # ~4 s : longueur fixe des exemples
SEED = 1234


# ---------- 5. Vérification ----------
if __name__ == "__main__":
    print("Environnement :", ENV)
    print("LA_ROOT       :", LA_ROOT)
    if LA_ROOT is None:
        print("⚠ Données introuvables (normal sur Colab tant qu'il n'y a pas d'échantillon)")
    else:
        for s in ["train", "dev", "eval"]:
            ok_p = os.path.exists(PROTOCOLS[s])
            n = len(os.listdir(AUDIO_DIRS[s])) if os.path.exists(AUDIO_DIRS[s]) else 0
            print(f"{s:5s} | protocole {'OK' if ok_p else 'MANQUANT'} | {n} fichiers audio")
