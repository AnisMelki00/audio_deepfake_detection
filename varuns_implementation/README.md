**Audio deepfake detection: first-stage experiment**

This is the canonical copy of Varun's implementation inside the shared repository. See [the integration notes](../INTEGRATION.md) for differences from the colleague's root-level pipeline and setup on another machine. On the existing workspace, the Python environment and caches are linked to their original locations under `Project/`; data, weights, source, and results live here.

This project prepares ASVspoof 2019 LA speech and DEMAND noise, verifies a pretrained Wav2Vec2 detector, and evaluates a frozen baseline. Noise fine-tuning and retrieval are later stages. The proposal and original planning document are preserved alongside this file.

**Steps 1–4 completed on November 13, 2026.** All 11 dataset files were verified; 4,000 speech recordings were prepared; the replacement detector passed its audit; 7,800 validation and 11,400 test inputs were scored. Eight scientific tests and the final manifest/score/SNR checks passed. No optimizer updates were performed.

| Test group | EER (%) | F1 | Spoof recall |
| --- | ---: | ---: | ---: |
| Clean | 0.67 | 0.971 | 0.947 |
| Validation/calibration environments | 5.36 | 0.917 | 0.866 |
| Environments excluded from calibration | 15.00 | 0.801 | 0.732 |

Noise rows are averages across their environment/SNR conditions. See `reports/baseline_results.md` for all 19 conditions and the limits of this balanced subset benchmark.

**Try the notebook**

Open [01_Inference_Walkthrough.ipynb](notebooks/01_Inference_Walkthrough.ipynb) and select **MLSP Project (Python 3.11)**, or the interpreter at `Project/.venv/bin/python`. It loads the verified weights, plays genuine/spoof examples, shows waveforms and spectrograms, compares predictions at three noise levels, and checks them against the saved baseline. All cells have saved outputs; no training or downloads are performed.

A [read-only HTML version](notebooks/01_Inference_Walkthrough.html) includes the saved plots, tables, and audio players. All 10 code cells executed successfully; the four example logits agreed with the saved baseline within 0.00001.

From this folder, launch JupyterLab with:

```bash
source env.sh
.venv/bin/python -m jupyterlab notebooks/01_Inference_Walkthrough.ipynb
```

Change the settings in step 2 to try another class, recording, noise environment, or listening SNR. Use **Restart Kernel → Run All** to rerun the walkthrough. CPU inference works for these few examples if CUDA is unavailable.

Run commands from this folder. The isolated environment is `.venv` (Python 3.11); `requirements.lock.txt` records the installed package versions. The CUDA build is PyTorch 2.9.1 with CUDA 12.8. A local RTX 5090 with approximately 32 GB VRAM passed a CUDA computation check.

```bash
source env.sh
.venv/bin/python src/download_data.py --jobs 4
.venv/bin/python src/prepare_data.py
.venv/bin/python src/download_model.py
.venv/bin/python src/verify_model.py
.venv/bin/python src/evaluate.py --batch-size 32 --device cuda
```

Run these steps in order. Downloads resume from `.part` files and validate official checksums plus ZIP CRCs. Evaluation resumes from saved score rows if the input manifest, model, preprocessing, and batch size match. All dependencies, caches, downloaded data, weights, and outputs are stored under this project folder.

**Data protocol**

| Partition | Official partition | Genuine | Spoof |
| --- | --- | ---: | ---: |
| Train | LA train | 1,200 | 1,200 |
| Validation | LA dev, 60% of protocol speaker IDs | 300 | 300 |
| Support reserve | LA dev, remaining 40% | 200 | 200 |
| Test | LA eval | 300 | 300 |

The seed is 42. Sampling balances attack/speaker strata, and all project partitions have distinct speakers and utterances. The actual development CM protocol contains 20 speaker IDs across its genuine and spoof trials, giving 12 validation and eight support speakers. Speech and noise audit details are written to `reports/data_audit.json`. The complete official LA archive is retained, while only selected speech files are extracted.

Designated training/validation noise: DKITCHEN, OOFFICE, STRAFFIC, TBUS. Held-out noise: NPARK, TMETRO. At this frozen-baseline stage, the first four have only been used for validation/threshold calibration; no project weights have been trained on DEMAND. Existing `seen`/`held_out` fields describe the planned experiment partition. Only channel 01 is extracted; the archives retain all original channels. Nonoverlapping time intervals and guard gaps separate noise reserved for training, validation, support, and testing. Mixtures use 20, 10, and 0 dB SNR; SNR is measured on valid speech before normalization and padding. No clipping or denoising is applied.

The validation matrix contains 7,800 inputs (600 × 13 conditions); test contains 11,400 inputs (600 × 19). These are repeated conditions of the same underlying utterances, not independent additional speech recordings.

**Model selection and preprocessing**

The provisional CAA checkpoint's linked GitHub repository was unavailable (404), preventing the source audit. The replacement is the Wav2Vec2 checkpoint in [AudioInsight's model repository](https://huggingface.co/rudranshiverma/audio-deepfake-detection-model), using the pinned [published training and inference code](https://github.com/rudranshiverma/audioinsight-deepfake-audio-detection/tree/6edf4d952edd5273ad0e1099b8fc99e7225680a1). Model verification must pass before evaluation.

The published training pipeline uses ASVspoof LA train for updates and LA dev for checkpoint selection. It includes RawBoost augmentation. Therefore this is an existing augmented detector before project adaptation. The public code does not establish all historical data exposure; model provenance and this limitation are recorded in `reports/model_audit.md`.

The model combines Wav2Vec2 hidden layers, attention pooling, and a binary head producing a spoof logit. Its input is the first four seconds, normalized before right zero-padding. This replaces the initial plan's provisional center crop. Labels are genuine=0 and spoof=1. Future fine-tuning must use binary cross-entropy with logits for this single-output head.

Thresholds are selected exclusively on clean and seen-noise validation inputs, with each group receiving half the total weight. The chosen threshold maximizes weighted spoof F1; ties favor the logit nearest zero, then the lower threshold. The same threshold is applied to every test condition. EER is computed separately from the continuous logits.

**Outputs**

- `data/downloads/`: original archives and dataset documents.
- `data/provenance/`: official metadata, source URLs, hashes, and pinned model/source revisions.
- `data/raw/`: selected original speech and noise channel files.
- `data/manifests/`: speech partitions, noise time intervals, fixed validation/test mixtures.
- `reports/data_audit.md` and `reports/model_audit.md`: verification outcomes.
- `runs/pretrained_baseline/`: per-example scores, threshold selection, progress, and run fingerprints.
- `reports/baseline_results.md` and `reports/baseline_metrics.csv`: measured results for all 19 test conditions.
- `reports/figures/`: baseline EER curves and waveform/spectrogram examples.
- `runs/setup/download.log`: acquisition progress and resumptions.

Scientific checks:

```bash
.venv/bin/python -m pytest -q tests
```

To recreate the environment with a Python 3.11 installation, create a virtual environment and install `requirements.lock.txt`, adding `https://download.pytorch.org/whl/cu128` as an extra package index for the pinned CUDA wheels. The included project-local `uv` executable can also install the lock file. GPU access is required for the verification script and the default evaluation command.

Dataset sources: [ASVspoof 2019 official release](https://doi.org/10.7488/ds/2555), [DEMAND official release](https://zenodo.org/records/1227121). Retain their attribution/license documents. The replacement model's card identifies its weights as MIT-licensed; upstream third-party notices are preserved with the downloaded source snapshot.
