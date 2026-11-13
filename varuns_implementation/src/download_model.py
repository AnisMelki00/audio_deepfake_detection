"""Fetch the audited alternative checkpoint and its pinned upstream sources."""
from datetime import datetime, timezone
import json
import urllib.request
from common import ROOT, save_json, sha256

MODEL_REPO = 'rudranshiverma/audio-deepfake-detection-model'
MODEL_REVISION = 'ddb4d7cf009e039d5f6f63e0f005cd35c24eea6c'
SOURCE_REPO = 'rudranshiverma/audioinsight-deepfake-audio-detection'
SOURCE_REVISION = '6edf4d952edd5273ad0e1099b8fc99e7225680a1'
EXPECTED_SHA256 = '58dd55996a0c759c8eb97b64bd0f6ef35b2e41090d97fafdcca9521374576212'
MODEL_DIR = ROOT / 'models/pretrained/audioinsight'


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=90) as r:
        path.write_bytes(r.read())


def main():
    from huggingface_hub import hf_hub_download
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = hf_hub_download(MODEL_REPO, 'wav2vec2_seed0.pt', revision=MODEL_REVISION,
                                 local_dir=str(MODEL_DIR))
    actual = sha256(checkpoint)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(f'Checkpoint hash mismatch: {actual}')
    source_files = ['README.md', 'THIRD_PARTY_LICENSES.md', 'backend/config.py', 'backend/inference.py',
                    'backend/preprocess.py', 'src/audio_utils.py', 'src/rawboost.py',
                    'notebooks/00_data_prep.ipynb', 'notebooks/02_wav2vec2.ipynb', 'notebooks/03_score_dump.ipynb']
    hashes = {}
    for relative in source_files:
        destination = MODEL_DIR / 'upstream' / relative
        fetch(f'https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_REVISION}/{relative}', destination)
        hashes[relative] = sha256(destination)
    fetch(f'https://huggingface.co/{MODEL_REPO}/raw/{MODEL_REVISION}/README.md', MODEL_DIR/'model_card.md')
    provenance = dict(repo=MODEL_REPO, revision=MODEL_REVISION, filename='wav2vec2_seed0.pt',
                      sha256=actual, expected_sha256=EXPECTED_SHA256,
                      source_repo=SOURCE_REPO, source_revision=SOURCE_REVISION, source_hashes=hashes,
                      retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                      rejected_candidate='caa-speech-detection-asvspoof2019/wav2vec2-v2-unfrozen',
                      rejection_reason='Referenced source repository returns HTTP 404; exact preprocessing and training code unavailable.')
    save_json(ROOT / 'data/provenance/model.json', provenance)
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == '__main__':
    main()
