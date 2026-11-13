**Frozen pretrained baseline results**

Evaluated 11,400 inputs from 600 distinct test utterances in 19 conditions. No optimizer updates were performed.
The fixed spoof-logit threshold is 5.0053277, selected exclusively from 7,800 validation inputs.
Clean and seen-noise validation examples each received half the total calibration weight.

| Test condition | EER (%) | F1 | Spoof recall |
| --- | ---: | ---: | ---: |
| DKITCHEN_0dB | 4.333 | 0.9470 | 0.9233 |
| DKITCHEN_10dB | 3.667 | 0.9420 | 0.8933 |
| DKITCHEN_20dB | 2.000 | 0.9401 | 0.8900 |
| NPARK_0dB | 39.000 | 0.4785 | 0.3333 |
| NPARK_10dB | 3.333 | 0.9441 | 0.9000 |
| NPARK_20dB | 1.333 | 0.9457 | 0.9000 |
| OOFFICE_0dB | 3.667 | 0.9439 | 0.8967 |
| OOFFICE_10dB | 1.000 | 0.9343 | 0.8767 |
| OOFFICE_20dB | 0.667 | 0.9439 | 0.8967 |
| STRAFFIC_0dB | 35.333 | 0.6245 | 0.5100 |
| STRAFFIC_10dB | 3.000 | 0.9673 | 0.9367 |
| STRAFFIC_20dB | 1.333 | 0.9476 | 0.9033 |
| TBUS_0dB | 6.333 | 0.9255 | 0.8700 |
| TBUS_10dB | 2.333 | 0.9401 | 0.8900 |
| TBUS_20dB | 0.667 | 0.9476 | 0.9033 |
| TMETRO_0dB | 34.333 | 0.6008 | 0.4867 |
| TMETRO_10dB | 9.333 | 0.8919 | 0.8800 |
| TMETRO_20dB | 2.667 | 0.9437 | 0.8933 |
| clean | 0.667 | 0.9709 | 0.9467 |

Each row contains 300 genuine and 300 spoof utterances. EER uses the continuous logit ranking; its crossing threshold is not used for F1/recall.
Seen/held-out summaries are macro-averages over conditions, not independent additional speech samples.
The starting detector already received RawBoost augmentation. Held-out means excluded from this project’s training and validation noise assignments.
This 600-utterance balanced subset is not the full official evaluation benchmark. Results cover two held-out noise environments and have limited precision.

See baseline_metrics.csv for precision, accuracy, confusion counts, and the fixed threshold.
Per-example logits, sigmoid scores, mixture metadata, and calibration provenance are saved in runs/pretrained_baseline/.
Figures: figures/baseline_eer_by_snr.png, figures/baseline_eer_by_snr.pdf, and figures/noise_examples.png.
