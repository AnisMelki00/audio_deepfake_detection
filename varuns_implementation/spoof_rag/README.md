# Spoof-RAG: retrieval instead of retraining

We take a frozen Wav2Vec2 deepfake detector trained on ASVspoof 2019 LA and try to improve it on unseen ASVspoof 5 attacks by retrieving labelled clips of those attacks at test time. We compare this with LoRA trained on the same data with the same number of trainable parameters.

## Notebooks

| Notebook | What it covers |
|---|---|
| [00_setup](notebooks/00_setup.ipynb) | data, detector, parameter budgets, how to re-run |
| [01_encoder_comparison](notebooks/01_encoder_comparison.ipynb) | early study: which features work as retrieval keys |
| [02_main_comparison](notebooks/02_main_comparison.ipynb) | retrieval vs LoRA as the bank grows (Figure 1) |
| [03_ablations](notebooks/03_ablations.ipynb) | decoder, budget, AE + cross-attention, dynamic k, controls, in-context LoRA |
| [04_retrained_lora](notebooks/04_retrained_lora.ipynb) | LoRA when it can also train on the new clips |
| [05_forgetting](notebooks/05_forgetting.ipynb) | what each update does to LA19 |
| [06_lambda_selection](notebooks/06_lambda_selection.ipynb) | how the fusion weight is chosen |
| [07_stronger_detector](notebooks/07_stronger_detector.ipynb) | Anis's XLS-R + LoRA detector with retrieval, original numbers and rerun |
| [08_noisy_input](notebooks/08_noisy_input.ipynb) | noisy test clips, clean and noisy banks |
| [09_paper_tables](notebooks/09_paper_tables.ipynb) | every table and figure in the order of the report |

The notebooks are already run. They only read the small files in [`results/`](results/) and run on a CPU.

## Main results

Full scale, test EER (%) on the new attacks A17-A32, mean ± SD over 3 seeds.

| | Setting A: trained on ASVspoof 5 train | Setting B: trained on LA19 train |
|---|---|---|
| Frozen detector | 10.12 | 10.12 |
| LoRA rank 12, same data, no bank | 6.75 ± 1.02 | 10.70 ± 0.40 |
| Best retrieval, all new-attack clips in the bank | 3.01 ± 0.09 (RAD-style cross-attention) | 4.29 (kNN on detector embeddings, nothing trained) |
| LoRA retrained on all new clips | 0.18 ± 0.01 | - |

LoRA updates raise LA19 EER from 1.06% to 1.7-3.8%. AE-based retrieval keeps it at 1.1% (notebook 05).

With a stronger detector (XLS-R 300M + LoRA, trained on LA19 with ESC-50 noise) and a smaller bank and test set (4,966 and 11,378 clips), kNN fusion lowers test EER from 4.74 ± 0.56 to 1.36 ± 0.55 on clean clips, and from 7.59 ± 0.76 to 5.32 ± 0.44 with unknown noise at 10 dB SNR and a clean + noisy bank (notebooks 07 and 08).

## Code

| File | Contents |
|---|---|
| `spoofrag/config.py` | `Setup(scale, variant, seed)`: paths, data roles, banks, budgets |
| `spoofrag/data.py` | manifests, audio loading, cached detector features |
| `spoofrag/models.py` | detector pieces, autoencoder, cross-attention branch, LoRA, in-context LoRA |
| `spoofrag/retrieval.py` | keys, nearest neighbours, kNN score, score fusion, choice of λ |
| `spoofrag/train.py` | training loops |
| `spoofrag/experiments.py` | `run_suite`, `run_forgetting`, `run_oracle_lambda` |
| `spoofrag/noisy.py` | XLS-R + LoRA detector, ESC-50 noise, noisy-input evaluation |
| `spoofrag/download.py` | downloads the datasets and the detector checkpoint |
| `run_experiments.py` | runs the experiments from scratch |
| `spoofrag/results.py` | `export()` copies results into `results/`; tables and figures |

The package uses the detector, audio and metric code in `../src/`. How to install and re-run everything is in the [main README](../../README.md#how-to-reproduce). We checked the package against the saved results by re-scoring the saved checkpoints: the EERs and data splits match.

Not in git: raw data, model weights, checkpoints and feature caches (`runs/`, about 230 GB). The reduced-scale suite and the encoder study (notebook 01) were run with older scripts, so only their results are kept here.
