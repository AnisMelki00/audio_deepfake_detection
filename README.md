# Retrieval instead of retraining: audio deepfake detection

Course project by Varun Dhanraj and Mohamed Anis Melki (Université Laval).

Deepfake detectors get much worse on speech generators they were not trained on. The usual fix is to retrain them for every new generator. We keep the detector frozen instead and add labelled clips of the new attacks to a bank. At test time, each clip is compared with its nearest neighbours in the bank. We compare this with LoRA fine-tuning using the same training data and the same number of parameters.

## Results

Test EER (%) on the 16 new attacks of ASVspoof 5, mean ± SD over 3 seeds. "Old data" means that no module was trained on the new attacks.

| | Trained on ASVspoof 5 train | Trained on ASVspoof 2019 LA |
|---|---|---|
| Frozen Wav2Vec2 detector | 10.12 | 10.12 |
| LoRA, old data | 6.75 ± 1.02 | 10.70 ± 0.40 |
| Best retrieval, old data + bank of new clips | **3.01 ± 0.09** | **4.29** |
| LoRA retrained on the new clips | 0.18 ± 0.01 | - |

* Retrieval beats LoRA when neither is trained on the new attacks, but it needs many clips in the bank. With 5 clips per attack it doesn't beat the larger LoRA.
* LoRA is much better if it can be retrained on the new clips. This raises its EER on the old data (ASVspoof 2019) from 1.1% to 1.7-3.5%, while retrieval with the autoencoder stays at 1.1%.
* Retrieval also helps a stronger detector (XLS-R + LoRA, trained with noise): from 4.74 ± 0.56 to 1.36 ± 0.55 on clean clips, and from 7.59 ± 0.76 to 5.32 ± 0.44 with unknown noise at 10 dB SNR. This uses a smaller test set.

**Start here:** [09_paper_tables.ipynb](varuns_implementation/spoof_rag/notebooks/09_paper_tables.ipynb) shows every table and figure of the report in order. GitHub shows the saved outputs, nothing has to be installed.

## Where to find things

| Folder | Contents |
|---|---|
| [`varuns_implementation/spoof_rag/`](varuns_implementation/spoof_rag/) | code, notebooks and saved results of the report |
| [`varuns_implementation/src/`](varuns_implementation/src/) | Wav2Vec2 detector, audio and metric code, download scripts |
| [`Pipeline + KNN experiment/`](Pipeline%20%2B%20KNN%20experiment/) | first XLS-R + kNN run: scores, embeddings and notebooks |
| `*.py` in this folder | XLS-R fine-tuning with LoRA and noise (written for Kaggle) |

| In the report | Notebook |
|---|---|
| All tables and figures | [09_paper_tables](varuns_implementation/spoof_rag/notebooks/09_paper_tables.ipynb) |
| Data, detector, parameter budgets (Appendix A) | [00_setup](varuns_implementation/spoof_rag/notebooks/00_setup.ipynb) |
| Table 1, Figure 1, Appendix G and H | [02_main_comparison](varuns_implementation/spoof_rag/notebooks/02_main_comparison.ipynb) |
| Table 2, Appendix B and F | [03_ablations](varuns_implementation/spoof_rag/notebooks/03_ablations.ipynb) |
| LoRA retrained on the new clips (Appendix C) | [04_retrained_lora](varuns_implementation/spoof_rag/notebooks/04_retrained_lora.ipynb) |
| Effect on the old domain (Appendix D) | [05_forgetting](varuns_implementation/spoof_rag/notebooks/05_forgetting.ipynb) |
| Why the LA19 encoders fail (Appendix E) | [06_lambda_selection](varuns_implementation/spoof_rag/notebooks/06_lambda_selection.ipynb) |
| Stronger detector (Section 4.7, Appendix I) | [07_stronger_detector](varuns_implementation/spoof_rag/notebooks/07_stronger_detector.ipynb) |
| Noisy input (Table 3, Appendix I) | [08_noisy_input](varuns_implementation/spoof_rag/notebooks/08_noisy_input.ipynb) |

## How to reproduce

### 1. Install

Python 3.11 on Linux. Training needs an NVIDIA GPU (we used an RTX 5090 with 32 GB). The notebooks run on a CPU.

```bash
git clone https://github.com/AnisMelki00/audio_deepfake_detection.git
cd audio_deepfake_detection/varuns_implementation
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

### 2. Tables and figures from the saved results (about a minute, no data needed)

```bash
cd spoof_rag/notebooks
jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
```

This only reads the small files in `spoof_rag/results/`. The confidence intervals of the forgetting tables are saved too. `R.forgetting('full', recompute=True)` computes them again from the saved scores (about 8 minutes).

### 3. Everything from scratch

```bash
cd varuns_implementation/spoof_rag
python -m spoofrag.download            # detector checkpoint, ASVspoof 2019 LA, ASVspoof 5, ESC-50
python run_experiments.py main         # Table 1, 2, Figure 1, Appendix B, C, F
python run_experiments.py forgetting   # Appendix D
python run_experiments.py oracle       # Appendix E
python run_experiments.py medium       # Appendix G
python run_experiments.py noisy        # Table 3, Appendix I
python run_experiments.py export       # copies the new results to spoof_rag/results/
```

Then run the notebooks again (step 2).

* **Disk:** about 300 GB for the datasets and 230 GB for features and checkpoints.
* **Time:** `main` takes about a day per seed (3 seeds). `noisy` trains six detectors, about 5 minutes per epoch and 4 to 8 epochs each. Every step continues where it stopped if it is restarted.
* Seeds are fixed, but GPU training is not fully deterministic, so expect small differences.
* The reduced-scale results (Appendix H) and notebook 01 come from older scripts. Only their results are in the repository.

### 4. The first XLS-R run

The scripts in this folder were written for Kaggle. The paths are at the top of `config.py` and of each script, and `peft` has to be installed.

1. `make_asvspoof_splits.py` and `make_noise_split.py` make the data splits.
2. `run_experiment_serie1.py` to `run_experiment_serie5.py` compare LoRA settings. The selected model is `lora_alpha_4_all_attn_ff`.
3. `run_test.py` and `test_metrics.py` evaluate it on ASVspoof 2019 LA.
4. `split_asvspoof5.py` and `extract_audio.py` make the ASVspoof 5 bank and test set.
5. `Pipeline + KNN experiment/pipeline.ipynb` computes the scores and embeddings, and `KNN.ipynb` the retrieval results.

The checkpoint of this run is not in the repository, but its scores and embeddings are, so `KNN.ipynb` can be run after changing its `/content` paths. For the report we trained the same model again with three seeds (`run_experiments.py noisy`). The first run got 4.44% without and 0.81% with retrieval, the new runs 4.74 ± 0.56% and 1.73 ± 0.96% with the same rule (notebook 07).

With transformers 4.57.6, `from_pretrained(..., use_weighted_layer_sum=True)` leaves the layer weights uninitialised and training can fail. `spoofrag/noisy.py` sets them to a plain average first.

## Data and models

* [ASVspoof 2019 LA](https://datashare.ed.ac.uk/handle/10283/3336)
* [ASVspoof 5](https://zenodo.org/records/14498691)
* [ESC-50](https://github.com/karolpiczak/ESC-50)
* [AudioInsight Wav2Vec2 detector](https://huggingface.co/rudranshiverma/audio-deepfake-detection-model)
* [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m)
