"""config.py : configuration centrale du projet (chemins + paramètres)."""
import os
# ---------- 1. Environnement ----------
# KAGGLE_KERNEL_RUN_TYPE n'existe que dans les notebooks Kaggle
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
ENV = "kaggle" if ON_KAGGLE else "colab"


# ---------- 2. Recherche automatique des datasets ----------
def find_parent(search_dir, filename, levels):
    """Cherche `filename` sous search_dir (sans entrer dans les dossiers audio)
    et remonte de `levels` dossiers."""
    skip = {"flac", "audio", "__MACOSX"}
    for root, dirs, files in os.walk(search_dir):
        dirs[:] = [d for d in dirs if d not in skip]
        if filename in files:
            path = os.path.join(root, filename)
            for _ in range(levels):
                path = os.path.dirname(path)
            return path
    return None


if ON_KAGGLE:
    SEARCH_DIR = "/kaggle/input"
    OUT_DIR = "/kaggle/working/outputs"     # checkpoints, scores, embeddings
    NOISE_DIR = "/kaggle/working/noises"    # bruits convertis en 16 kHz
else:
    SEARCH_DIR = "/content"
    OUT_DIR = "/content/outputs"
    NOISE_DIR = "/content/noises"

# .../LA/ASVspoof2019_LA_cm_protocols/<fichier> -> remonter 2 fois = LA
LA_ROOT = find_parent(SEARCH_DIR, "ASVspoof2019.LA.cm.train.trn.txt", 2)
# .../ESC-50-master/meta/esc50.csv            -> remonter 2 fois = ESC-50-master
ESC50_ROOT = find_parent(SEARCH_DIR, "esc50.csv", 2)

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
MAX_LEN = 64000     # ~4 s : longueur fixe des exemples
SEED = 1234
BATCH_SIZE = 16
NUM_WORKERS = 2
EPOCHS = 20
USE_LORA = True
FREEZE_SSL = False
GRAD_CLIP = 1.0
W_CLEAN = 0.5
W_NOISY = 0.5
PATIENCE = 3
WARMUP_STEPS = 0.1
# ---------- 5. Labels et sous-ensembles ----------
LABEL2ID = {"bonafide": 0, "spoof": 1}
TRAIN_SPOOF_PER_ATTACK = 1000   # spoof gardés par attaque dans le train
DEV_SPOOF_PER_ATTACK = 500      # spoof gardés par attaque dans le dev
# ---------- Modèle ----------
SSL_MODEL = "facebook/wav2vec2-xls-r-300m"   # wav2vec 2.0 XLS-R, 300M paramètres

# ---------- 6. Vérification (seulement avec "python config.py") ----------
if __name__ == "__main__":
    print("Environnement :", ENV)
    print("LA_ROOT       :", LA_ROOT)
    print("ESC50_ROOT    :", ESC50_ROOT)
    print("NOISE_DIR     :", NOISE_DIR)
    print("OUT_DIR       :", OUT_DIR)
    if LA_ROOT is None:
        print("⚠ ASVspoof introuvable")
    else:
        for s in ["train", "dev", "eval"]:
            ok_p = os.path.exists(PROTOCOLS[s])
            n = len(os.listdir(AUDIO_DIRS[s])) if os.path.exists(AUDIO_DIRS[s]) else 0
            print(f"{s:5s} | protocole {'OK' if ok_p else 'MANQUANT'} | {n} fichiers audio")
    if ESC50_ROOT is None:
        print("⚠ ESC-50 introuvable (prepare_noises.py le téléchargera)")
