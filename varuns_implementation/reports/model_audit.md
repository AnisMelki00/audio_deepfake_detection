**Model verification**

Selected the AudioInsight Wav2Vec2 checkpoint. The initially proposed CAA checkpoint was rejected because its source repository returns 404.

Published training code uses LA train for gradient updates and LA dev for checkpoint selection. The model already used RawBoost augmentation; this is not an entirely clean-trained baseline. DEMAND exposure is not documented in that training code.

The source and weight revisions are pinned in data/provenance/model.json. The downloaded checkpoint matches the SHA-256 published in the source repository.

Parameters: 94,667,151. Upstream output error: 0. Repeated evaluation was identical.
Both classifier and final transformer gradients were nonzero. Optimizer steps performed: 0.
GPU: NVIDIA GeForce RTX 5090. Batch 32 throughput: 570.1 inputs/second; peak allocated GPU memory: 2.35 GiB.

The architecture uses learned layer weights, attention pooling, and a single spoof logit. Future fine-tuning should use binary cross-entropy with logits and preserve this head.
The first four seconds are used to match upstream preprocessing; this replaces the provisional center crop in the initial plan.
The checkpoint authors report development/evaluation metrics; those are not our measured project results. Historical data exposure cannot be proven absent solely from public code.
