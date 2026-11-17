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
else:
    SEARCH_DIR = "/content"
    OUT_DIR = "/content/outputs"

if "COLAB_RELEASE_TAG" in os.environ and not os.path.exists("/content/ESC-50"):
    !git clone -q https://github.com/karolpiczak/ESC-50.git /content/ESC-50

# .../LA/ASVspoof2019_LA_cm_protocols/<fichier> -> remonter 2 fois = LA
LA_ROOT = find_parent(SEARCH_DIR, "ASVspoof2019.LA.cm.train.trn.txt", 2)
# .../ESC-50-master/meta/esc50.csv            -> remonter 2 fois = ESC-50-master
ESC50_ROOT = find_parent(SEARCH_DIR, "esc50.csv", 2)

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 3. Chemins ASVspoof ----------
PROTO_DIR = f"{LA_ROOT}/ASVspoof2019_LA_cm_protocols" if LA_ROOT else None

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
PATIENCE = 3
WARMUP_STEPS = 0.1
SPLIT_DIR       = os.path.join(SEARCH_DIR,"/asv_splits")      # adapte
NOISE_SPLIT_DIR = os.path.join(SEARCH_DIR,"/noise_splits")    # adapte
SNR_LEVELS      = [0, 5, 10, 15, 20]
DEV_WEIGHTS     = {"clean": 0.4, "noisy_known": 0.3, "noisy_unknown": 0.3}

BATCH_SIZE = 8
TRAIN_SPOOF_PER_ATTACK = 1000
WARMUP_RATIO = 0.1          # remplace WARMUP_STEPS (c'est une fraction)
LR_HEAD, LR_LORA, LR_LAYER_WEIGHTS, LR_BACKBONE = 1e-3, 3e-4, 1e-2, 1e-6
WEIGHT_DECAY = 0.01
# ---------- 5. Labels et sous-ensembles ----------
LABEL2ID = {"bonafide": 0, "spoof": 1}
TRAIN_SPOOF_PER_ATTACK = 1000   # spoof gardés par attaque dans le train
DEV_SPOOF_PER_ATTACK = 500      # spoof gardés par attaque dans le dev
# ---------- Modèle ----------
SSL_MODEL = "facebook/wav2vec2-xls-r-300m"   # wav2vec 2.0 XLS-R, 300M paramètres

# ---------- 6. Vérification (seulement avec "python config.py") ----------
