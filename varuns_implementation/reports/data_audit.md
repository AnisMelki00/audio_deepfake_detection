**Data preparation audit**

All selected audio decoded successfully at 16 kHz mono.

| Partition | Genuine | Spoof | Speakers |
| --- | ---: | ---: | ---: |
| train | 1200 | 1200 | 20 |
| validation | 300 | 300 | 12 |
| support | 200 | 200 | 8 |
| test | 300 | 300 | 67 |

Utterances, speakers, and identical decoded recordings are disjoint across project partitions.
Noise intervals are separated by at least four seconds; one microphone channel is extracted per environment.
Validation inputs: 7800; test inputs: 11400.
All mixture crops and noise positions are fixed in the CSV manifests. Held-out noise never occurs in validation.

The complete source archives remain in data/downloads. Only selected speech and channel 01 of each noise recording are extracted.
This is a balanced subset benchmark, not an estimate under the original corpus class prevalence.
Detailed attack counts, speaker IDs, and file hashes are in data_audit.json and data/manifests/.
