"""Spoof-RAG: improving a frozen deepfake detector on new attacks by retrieval instead of retraining.

config       experiment settings and paths
data         manifests and cached detector features
models       autoencoder, cross-attention branch, LoRA, in-context LoRA
retrieval    nearest neighbours, kNN score, score fusion
train        training loops
experiments  the experiment drivers
noisy        XLS-R detector and the noisy-input experiment
results      tables and figures for the notebooks
download     datasets and detector checkpoint
"""
import sys
from pathlib import Path

# The detector, audio and metric code lives in varuns_implementation/src
_SRC = Path(__file__).resolve().parents[2] / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
