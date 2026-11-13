# Audio deepfake detection

This repository contains two implementations of audio deepfake detection under environmental noise:

- The original implementation lives in the root Python files. It uses Wav2Vec2 XLS-R and ESC-50, with training code configured for Kaggle/Colab.
- [Varun's implementation](varuns_implementation/README.md) contains the verified AudioInsight detector, ASVspoof/DEMAND data protocol, frozen-baseline results, and an executed inference notebook. Noise fine-tuning is the next stage.

Open the [inference notebook](varuns_implementation/notebooks/01_Inference_Walkthrough.ipynb), or its [saved HTML preview](varuns_implementation/notebooks/01_Inference_Walkthrough.html).

On the existing local workspace, launch it from this repository:

```bash
cd varuns_implementation
source env.sh
.venv/bin/python -m jupyterlab notebooks/01_Inference_Walkthrough.ipynb
```

See [INTEGRATION.md](INTEGRATION.md) for the compatibility assessment, directory layout, setup on another machine, and shared fine-tuning direction. Model weights, raw datasets, environments, and caches are excluded from Git; acquisition scripts and manifests are included.
