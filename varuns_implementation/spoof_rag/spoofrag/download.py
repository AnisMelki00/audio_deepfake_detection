"""Download the three datasets and the detector checkpoint into the folders the code expects.

Usage (from varuns_implementation/spoof_rag):
  python -m spoofrag.download               everything
  python -m spoofrag.download esc50 model   only some parts (model, la19, asvspoof5, esc50)

Needs about 300 GB for the archives and the extracted audio, most of it for ASVspoof 5.
Finished downloads are skipped, so the command can be restarted.
"""
import csv
import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .config import ROOT

DOWNLOADS = ROOT / 'data/downloads'
RAW = ROOT / 'data/raw'
ZENODO = 'https://zenodo.org/api/records/14498691'   # ASVspoof 5
ESC_COMMIT = '33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
ESC_URL = f'https://codeload.github.com/karolpiczak/ESC-50/zip/{ESC_COMMIT}'


# Download to a .part file first, so an interrupted download is never taken for a finished one
def fetch(url, path, md5=None):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    digest = hashlib.md5()
    print('downloading', path.name, flush=True)
    with urllib.request.urlopen(url, timeout=90) as r, open(part, 'wb') as f:
        while block := r.read(1 << 22):
            f.write(block)
            digest.update(block)
    if md5 and digest.hexdigest() != md5:
        raise RuntimeError(f'wrong checksum for {path.name}, please try again')
    part.rename(path)
    return path


# AudioInsight Wav2Vec2 checkpoint
def model():
    import download_model
    download_model.main()


# ASVspoof 2019 LA
def la19():
    import subprocess
    script = ROOT / 'src/download_data.py'
    subprocess.run([sys.executable, str(script), '--only', 'asvspoof2019_la'], check=True)
    with zipfile.ZipFile(DOWNLOADS / 'asvspoof2019_la/LA.zip') as z:
        z.extractall(RAW / 'asvspoof2019_la')


# ASVspoof 5: protocols, train (flac_T), dev (flac_D) and eval (flac_E_eval)
def asvspoof5():
    folder = DOWNLOADS / 'asvspoof5'
    with urllib.request.urlopen(ZENODO, timeout=90) as r:
        files = {f['key']: f for f in json.load(r)['files']}
    for name, f in sorted(files.items()):
        done = folder / name.replace('.tar', '.extracted')
        if '.tar' not in name or done.exists():
            continue
        path = fetch(f['links']['self'], folder / name, f['checksum'].split(':')[1])
        target = RAW / 'asvspoof5'
        if 'protocols' in name:
            target = folder / 'protocols'
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path) as t:
            t.extractall(target, filter='data')
        done.touch()


# ESC-50 at 16 kHz. Nine clips are left out because their source recording is in more than one fold or class.
def esc50():
    archive = fetch(ESC_URL, DOWNLOADS / 'esc50.zip')
    out = RAW / 'esc50/audio16k'
    meta = ROOT / 'data/provenance/esc50/esc50.csv'
    out.mkdir(parents=True, exist_ok=True)
    meta.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        top = z.namelist()[0].split('/')[0]
        with z.open(f'{top}/meta/esc50.csv') as src, open(meta, 'wb') as dst:
            shutil.copyfileobj(src, dst)
        clips = list(csv.DictReader(open(meta)))
        places = {}
        for c in clips:
            places.setdefault(c['src_file'], set()).add((c['fold'], c['category']))
        for c in clips:
            path = out / c['filename']
            if len(places[c['src_file']]) > 1 or path.exists():
                continue
            with z.open(f"{top}/audio/{c['filename']}") as f:
                wave, rate = sf.read(f, dtype='float32')
            assert rate == 44100
            sf.write(path, resample_poly(wave, 160, 441).astype(np.float32), 16000, subtype='FLOAT')


if __name__ == '__main__':
    parts = {'model': model, 'la19': la19, 'asvspoof5': asvspoof5, 'esc50': esc50}
    for name in sys.argv[1:] or parts:
        print('==', name, flush=True)
        parts[name]()
