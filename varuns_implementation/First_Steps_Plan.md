**First steps: data preparation, baseline evaluation, and noise fine-tuning**

Prepared November 13, 2026, from `Project_Proposal_VD.docx`.

The first deliverable should be a reproducible comparison between an existing audio deepfake detector and that same detector after one fine-tuning run using clean speech and environmental noise. Retrieval comes afterward, but we should reserve its speech and noise partitions now. This document is a plan; no datasets, model weights, or training dependencies have been downloaded or installed.

All proposed files, environments, caches, and results belong under `/home/varun/ML For Signal Processing/Project`.

**1. Establish the environment and verify the starting detector**

The local inspection found approximately 926 GiB of available disk space and 31 GiB of RAM. The existing parent-folder environment uses Python 3.14 and does not contain the required ML packages. `nvidia-smi` reported that GPU access was blocked by the operating system in this session; this does not establish that the computer has no GPU.

Create a separate `Project/.venv`, initially targeting Python 3.11 for compatibility with research code. Install and lock the versions needed by the chosen model: PyTorch, Transformers, a compatible TorchAudio release, NumPy, SciPy, SoundFile, scikit-learn, Matplotlib, pandas, PyYAML, and huggingface-hub. Check the [official TorchAudio compatibility guidance](https://docs.pytorch.org/audio/stable/installation.html) when choosing the PyTorch/audio pair. Use SoundFile for WAV/FLAC decoding and TorchAudio for signal processing where appropriate. Put model, package, and plotting caches under `Project/.cache`.

Use local CUDA if a tensor allocation and a small forward/backward pass succeed. Otherwise prepare a Colab notebook using the same configuration and manifests. A GPU with approximately 16 GB VRAM is a sensible initial target, subject to the pilot measurement. Colab files are temporary working copies; return checkpoints, manifests, logs, and reports to the local `Project` folder. Runtime availability and training duration are not yet verified.

**Provisional model choice:** [caa-speech-detection-asvspoof2019/wav2vec2-v2-unfrozen](https://huggingface.co/caa-speech-detection-asvspoof2019/wav2vec2-v2-unfrozen). Its author reports a Wav2Vec2-base encoder with a binary classifier, about 95 million parameters, 16 kHz / four-second inputs, and training on the ASVspoof 2019 LA training partition without augmentation. These properties fit the proposal. This is an author's provenance claim, not an independently reproduced result.

Before accepting this checkpoint, inspect its [source repository](https://github.com/sebastiaoteixeira/caa-ai-generated-speech-detector), preprocessing, training split handling, and checkpoint-selection logic. The repository could not be retrieved during this review. The [file listing](https://huggingface.co/caa-speech-detection-asvspoof2019/wav2vec2-v2-unfrozen/tree/main) shows a 607 MB `best.pt`, whereas the card estimates 362 MB; budget for the actual listed file and inspect its contents. Its [training summary](https://huggingface.co/caa-speech-detection-asvspoof2019/wav2vec2-v2-unfrozen/blob/main/summary.json) distinguishes the best validation-loss epoch from the best development-EER epoch, so record which weights were uploaded.

The acceptance checks are:

- Recover the exact architecture and preprocessing; load all learned encoder and classifier parameters without silently initializing missing layers.
- Verify documented label order, score direction, waveform normalization, padding, and pooling. Do not assume a generic Hugging Face classification loader supports this custom checkpoint.
- Verify that evaluation utterances were excluded from gradient training. Record any development-set selection and any evidence of evaluation-driven model selection. A model card alone cannot prove that all historical overlap is absent.
- Pin the model revision and source revision, save hashes, and confirm finite predictions, repeatable evaluation, and nonzero gradients in the layers to be fine-tuned.

Avoid selecting a checkpoint solely on its reported accuracy. For example, [mo-thecreator/Deepfake-audio-detection](https://huggingface.co/mo-thecreator/Deepfake-audio-detection) leaves its training-data description unspecified. The [NII AntiDeepfake training list](https://huggingface.co/nii-yamagishilab/wav2vec-small-anti-deepfake-nda) includes ASVspoof 2019 and 2021 without establishing split-level exclusion in that table; it therefore needs a separate overlap audit.

If the provisional checkpoint fails these checks, first seek another documented train-only Wav2Vec2 detector. The reproducible fallback is [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) plus a binary classification head, trained on clean project-training speech to establish a baseline, followed by noise fine-tuning. The base encoder alone is not a pretrained deepfake detector. This fallback adds a training stage and changes that part of the proposal; document the change explicitly before using it.

**2. Obtain the two datasets**

| Dataset | Official source and download | Initial use |
| --- | --- | --- |
| ASVspoof 2019 Logical Access | [University of Edinburgh DataShare](https://doi.org/10.7488/ds/2555): `LA.zip`, listed as 7.12 GB, plus README and license | Genuine and synthetic speech, official train/dev/eval partitions, and countermeasure labels |
| DEMAND | [Official Zenodo release](https://zenodo.org/records/1227121): selected `*_16k.zip` files | Environmental noise for controlled mixtures |

Download LA only; the PA archive is outside this experiment. Preserve the original countermeasure (`cm`) protocol files, which identify the speech labels and attacks. The [dataset README](https://datashare.ed.ac.uk/server/api/core/bitstreams/765597d6-633f-418a-96b0-39274a8d56c9/content) documents the directory structure, official speaker-disjoint partitions, and ODC-By license. Retain the attribution and license files with the data.

For DEMAND, start with these six environments. The environment allocation below is our proposed experimental design; freeze it before measuring model performance.

| Role | Environment IDs | Noise types |
| --- | --- | --- |
| Seen during project training and validation | `DKITCHEN`, `OOFFICE`, `STRAFFIC`, `TBUS` | Kitchen, office, traffic, bus |
| Held out from project training and validation | `NPARK`, `TMETRO` | Park, metro |

The six 16 kHz archives total approximately 660 MB from the published sizes. DEMAND supplies separate microphone channels and publishes archive checksums; preserve its CC BY-SA 3.0 attribution/license. Use one fixed channel per recording initially. Keep every channel of a recording in the same partition if other channels are later used. [DEMAND release and file inventory](https://zenodo.org/records/1227121).

Use resumable downloads, verify published checksums where available, and record local SHA-256 hashes, source URLs, retrieval dates, and archive sizes. Check archive integrity before extraction. Download the complete LA archive for a straightforward official-source workflow, then extract protocols and the selected speech files if selective extraction is practical. Training on 4,000 files does not imply that only 4,000 files can be downloaded from the official archive.

Allow roughly 9 GB of initial downloads including model assets, and reserve about 30–40 GB for archives, extracted files, environments, and checkpoints. These are planning allowances, not measured final sizes. Generate noisy examples on demand instead of saving every mixture as a WAV.

**3. Fix a reproducible 4,000-utterance speech subset**

| Project partition | Official source | Total utterances | Genuine / synthetic | Purpose |
| --- | --- | ---: | ---: | --- |
| Training | LA train | 2,400 | 1,200 / 1,200 | The only speech used for project gradient updates |
| Validation | LA dev | 600 | 300 / 300 | Checkpoint selection, decision thresholds, later retrieval settings |
| Reference/support reserve | Separate LA dev utterances | 400 | 200 / 200 | Later reference-bank construction and updates |
| Test | LA eval | 600 | 300 / 300 | Fixed final comparisons |
| Total | | 4,000 | 2,000 / 2,000 | |

Use a fixed seed, initially 42. Stratify synthetic speech across the available attack IDs and distribute examples across speakers. Split development speakers into validation and support groups before sampling, where protocol counts permit the targets. Preserve the official train/dev/eval separation; never pool all files and randomly repartition them.

Save a manifest with utterance ID, relative path, official split, project split, speaker ID, attack ID, label, sample rate, duration, and file hash. Use `0 = genuine`, `1 = spoof` internally, translating checkpoint outputs if necessary. All crops and noisy versions inherit their parent utterance's partition. Check for duplicate IDs and identical audio across partitions; consult the official source-utterance maps if needed to resolve related recordings.

These counts refer to project data. A public detector may already have trained on the full official training split, and its original authors may have used the development split for selection. State that history in the report. The balanced test subset is a small project benchmark, so its F1 score will not represent the original dataset's class prevalence. Report the chosen composition and avoid presenting its metrics as full-corpus results.

**4. Define audio processing and noise separation**

Decode speech as mono float32 at 16 kHz. Match the accepted checkpoint's preprocessing exactly. The initial input-length target is four seconds: random crops during training, a saved deterministic crop during validation/test, and the checkpoint's verified padding policy for shorter recordings. Crop positions and padding must be identical across pretrained and fine-tuned evaluations. This defines a four-second evaluation protocol; full-utterance scoring can be a later extension.

For target SNR `s` in dB, use:

```text
P_x   = mean(x ** 2)
P_n   = mean(n ** 2)
alpha = sqrt(P_x / (P_n * 10 ** (s / 10)))
y     = x + alpha * n
```

Compute power on the actual, unpadded speech crop and a matching noise segment. Handle near-silent speech/noise explicitly rather than dividing by near-zero power. Mix before the model's normalization. If peak control is required, apply one common gain to the entire mixture; avoid clipping, which changes the intended mixture. Verify the achieved component SNR numerically, targeting an error within 0.1 dB before model normalization.

Sample clean, 20 dB, 10 dB, and 0 dB training conditions with equal probability. Sample the four seen environments uniformly for noisy cases, independently of the genuine/spoof label. Balance the condition distribution across classes. Keep the initial augmentation limited to additive DEMAND noise so that the experiment remains interpretable.

Partition each noise recording by time before drawing clips. For seen recordings, an initial allocation is 0–50% for training, 52–65% for validation, 67–80% for reference/support, and 82–100% for test. For held-out recordings, use 0–40% for future support and 44–100% for test. Verify actual durations and make the gaps at least one crop long; every sampled noise segment must fit entirely inside its allocated interval. Apply the same time boundaries to all channels.

Save noise file, recording ID, channel, start sample, length, SNR, speech crop, and seed in the validation/test mixture manifests. This separates time segments even for seen environments and prevents future support examples from sharing noise samples with test examples. Temporal separation does not make segments from one environment fully independent; the report should acknowledge the small number of environments.

**5. Establish the frozen baseline before fine-tuning**

First run a small technical check using training/validation examples: decoding, label mapping, output shapes, repeatable scoring, SNR, and split checks. Save a few waveform and spectrogram comparisons to check that the intended mixtures were generated.

Then evaluate the accepted pretrained detector with fixed preprocessing and no parameter updates. The final test matrix has 19 conditions:

- One clean condition.
- Four seen environments at each of 20, 10, and 0 dB: 12 conditions.
- Two held-out environments at each of those SNRs: six conditions.

For 600 test utterances this gives 11,400 scored inputs per detector. Save per-example scores and condition metadata. Lock the experimental settings before this baseline test evaluation; test results must not guide model choice, hyperparameters, or stopping. Use validation diagnostics for any subsequent training decisions.

Report EER, spoof-class F1, and spoof-class recall, plus a confusion matrix. Select one decision threshold per detector on validation data using a predefined rule: maximize spoof-class F1 on an aggregate giving clean and seen-noise examples equal total weight. Fix that threshold across all test conditions. EER is separately calculated from the score curve; its test-derived crossing point must not become the threshold used for test F1/recall.

**6. Fine-tune once on clean and seen-noise speech**

Starting settings below are proposals to be confirmed for feasibility with training/validation data. They are not claimed optimal hyperparameters.

| Setting | Initial choice |
| --- | --- |
| Initialization | The exact accepted baseline detector, including its trained classifier |
| Trainable parameters | Classification head and final four transformer blocks; freeze the convolutional extractor and earlier blocks |
| Loss | Unweighted cross-entropy on the balanced training subset |
| Optimizer | AdamW |
| Learning rates | `1e-5` for trainable encoder layers; `1e-4` for the head |
| Weight decay | `1e-4` |
| Microbatch | 4 examples; lower only if memory requires it |
| Gradient accumulation | 8 steps, for effective batch size 32 |
| Precision | GPU mixed precision when supported |
| Schedule | Up to five epochs, 10% warmup followed by linear decay |
| Gradient clipping | Norm 1.0 |
| Checkpoint selection | Lowest validation selection score defined below |
| Early stopping | Two consecutive epochs without selection-score improvement |

Use the mean of clean validation EER and the macro-average EER across seen-noise validation conditions as the selection score. This gives clean preservation and noise performance equal influence. Inspect loss and clean metrics as diagnostics; select the checkpoint using the fixed rule. Do not carry over the public model's class weights without justification because our training sample is balanced.

Confirm gradients actually reach the selected encoder blocks; an inference wrapper containing `no_grad()` can accidentally prevent this. Run a short timing/memory pilot, then restart the formal run from the original baseline weights so pilot updates do not affect the comparison. Lower microbatch size and increase accumulation if needed; use gradient checkpointing if supported. Keep the number of trainable blocks fixed for the formal experiment.

Save best and latest checkpoints, optimizer/scheduler state, random states, train/validation curves, exact configuration, dataset manifest hashes, and environment versions. Estimate wall time from the pilot rather than promising a duration before GPU access is known.

**7. Compare the models and preserve the retrieval experiment**

Re-evaluate the selected fine-tuned checkpoint using exactly the same 11,400 test inputs and save its validation-selected threshold. Produce a CSV and plots comparing both models by environment and SNR, including clean speech. Report absolute EER changes in percentage points, along with F1 and recall changes. An improvement is an experimental outcome to measure, not a completion requirement.

If feasible, add paired bootstrap uncertainty estimates by resampling original speech utterances with all their condition versions together. Do not treat 11,400 augmented inputs as 11,400 independent speech recordings. Per-environment conclusions remain limited by the six selected environments.

The core comparison measures the effect of this fine-tuning procedure. Isolating the contribution of noise augmentation from the effect of additional training would require a clean-only fine-tuning control initialized from the same baseline. That is a useful optional extension, but adds a run beyond the proposal's core single adaptation stage.

For the later retrieval phase, preserve the 400 reserved speech examples. One workable allocation is 200 for the initial bank and 200 for an update pool, each class-balanced. Compare additions made from the same update utterances under held-out noise versus an equal-sized seen-noise control, using separate bank branches. Keep the initial bank fixed, keep support/test noise intervals disjoint, and never use test speech as a reference. Tune `k` and fusion weight using validation queries and seen-noise references only. Freeze the chosen detector, thresholds, and retrieval settings before adding held-out-noise support. “Unseen” refers to exclusion from project training and validation; unknown historical exposure must be disclosed.

**8. Planned folder layout and completion criteria**

The following layout is to be created during implementation; currently this plan is the only new project artifact.

```text
Project/
  Project_Proposal_VD.docx
  First_Steps_Plan.md
  README.md
  .venv/
  .cache/
  requirements.lock.txt
  configs/
    experiment.yaml
  data/
    downloads/
    raw/asvspoof2019_la/
    raw/demand/
    manifests/
    provenance/
  models/pretrained/
  src/
    download_data.py
    prepare_data.py
    audio.py
    detector.py
    train.py
    evaluate.py
  notebooks/
    train_colab.ipynb
  runs/
    pretrained_baseline/
    noise_finetuned/
  reports/
    data_audit.md
    model_audit.md
    first_stage_results.md
    metrics.csv
    figures/
```

Keep paths relative to the project root so the same scripts work locally and in Colab. Exclude audio, environments, caches, and weights from source control; keep reproducible configurations and manifests.

| Work block | Concrete output | Completion check |
| --- | --- | --- |
| Environment and model audit | Locked environment and accepted model provenance | Loads correctly; label direction and gradients checked; usable compute confirmed |
| Acquisition and splitting | Original archives, hashes, 4,000-utterance manifests, noise intervals | Files decode; labels/counts match; speech and noise separation checks pass |
| Baseline | Fixed-condition scores and metrics | Repeated evaluation is stable; threshold uses validation only |
| Noise fine-tuning | Best checkpoint and learning curves | Finite loss/gradients; saved checkpoint reloads; stopping uses validation only |
| Comparison | Metrics table, SNR plots, concise findings | Identical test inputs; clean/seen/held-out results reported separately |

Plan for roughly two weeks of the proposal's combined eight student-hours per week for this first stage, with download and GPU jobs running separately. This is an effort estimate; model-loading issues and compute availability could extend it. The immediate next implementation step is the environment/model audit and official data acquisition, followed by manifest preparation before any formal training.
