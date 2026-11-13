"""Download official ASVspoof LA and selected DEMAND archives, with provenance."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ['DKITCHEN', 'OOFFICE', 'STRAFFIC', 'TBUS', 'NPARK', 'TMETRO']


def fetch_json(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'MLSP-research-project/1.0'})
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2) + '\n')
    temporary.replace(path)


def discover():
    provenance = ROOT / 'data/provenance'
    bundles = fetch_json('https://datashare.ed.ac.uk/server/api/core/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45/bundles')
    original = next(x for x in bundles['_embedded']['bundles'] if x['name'] == 'ORIGINAL')
    bits = fetch_json(original['_links']['bitstreams']['href'] + '?size=100')
    save_json(provenance / 'asvspoof_official_metadata.json', bits)
    files = []
    wanted = {'LA.zip', 'README.txt', 'LICENSE_text.txt', 'asvspoof2019_evaluation_plan.pdf'}
    for bit in bits['_embedded']['bitstreams']:
        if bit['name'] in wanted:
            checksum = bit.get('checkSum', {})
            files.append(dict(dataset='asvspoof2019_la', name=bit['name'],
                              url=bit['_links']['content']['href'], size=bit['sizeBytes'],
                              checksum=checksum.get('value'), algorithm=checksum.get('checkSumAlgorithm', 'MD5').lower()))
    if not any(x['name'] == 'LA.zip' for x in files):
        raise RuntimeError('Official metadata did not contain LA.zip')
    demand = fetch_json('https://zenodo.org/api/records/1227121')
    save_json(provenance / 'demand_official_metadata.json', demand)
    wanted = {e + '_16k.zip' for e in ENVIRONMENTS} | {'DEMAND.pdf'}
    for entry in demand['files']:
        if entry['key'] in wanted:
            algorithm, checksum = entry['checksum'].split(':', 1)
            files.append(dict(dataset='demand', name=entry['key'], url=entry['links']['self'],
                              size=entry['size'], checksum=checksum, algorithm=algorithm))
    if sum(x['dataset'] == 'demand' for x in files) != 7:
        raise RuntimeError('Missing a selected DEMAND file')
    save_json(provenance / 'download_manifest.json', files)
    return files


def download(entry):
    path = ROOT / 'data/downloads' / entry['dataset'] / entry['name']
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.part')
    if not path.exists():
        for attempt in range(5):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == entry['size']:
                break
            headers = {'User-Agent': 'MLSP-research-project/1.0'}
            if offset:
                headers['Range'] = f'bytes={offset}-'
            try:
                request = urllib.request.Request(entry['url'], headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    append = offset > 0 and response.status == 206
                    if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise RuntimeError('Unexpected resume range')
                    if not append:
                        offset = 0
                    started = last = time.monotonic()
                    initial = offset
                    print(f'Downloading {entry["name"]}: {offset:,}/{entry["size"]:,} bytes', flush=True)
                    with partial.open('ab' if append else 'wb') as output:
                        while chunk := response.read(4 * 1024 * 1024):
                            output.write(chunk)
                            offset += len(chunk)
                            now = time.monotonic()
                            if now - last > 20:
                                rate = (offset - initial) / max(now - started, 0.001) / 1e6
                                print(f'{entry["name"]}: {offset / entry["size"]:.1%}, {rate:.1f} MB/s', flush=True)
                                last = now
                if partial.stat().st_size != entry['size']:
                    raise RuntimeError(f'Incomplete download: {partial.stat().st_size} != {entry["size"]}')
                break
            except (OSError, urllib.error.URLError, RuntimeError) as exc:
                if attempt == 4:
                    raise
                print(f'Retry {attempt + 1}: {entry["name"]}: {exc}', flush=True)
                time.sleep(min(2 ** attempt, 16))
        candidate = partial
    else:
        candidate = path
    print(f'Checking {entry["name"]}', flush=True)
    official = hashlib.new(entry['algorithm'])
    sha256 = hashlib.sha256()
    with candidate.open('rb') as source:
        while chunk := source.read(8 * 1024 * 1024):
            official.update(chunk)
            sha256.update(chunk)
    if candidate.stat().st_size != entry['size']:
        raise RuntimeError(f'Size mismatch: {candidate}')
    if entry['checksum'] and official.hexdigest() != entry['checksum'].lower():
        raise RuntimeError(f'Checksum mismatch: {candidate}; preserving file for inspection')
    if entry['name'].endswith('.zip'):
        with ZipFile(candidate) as archive:
            bad = archive.testzip()
            if bad:
                raise RuntimeError(f'ZIP CRC failed: {bad}')
    if candidate != path:
        candidate.replace(path)
    record = dict(entry, path=str(path.relative_to(ROOT)), sha256=sha256.hexdigest(),
                  verified_at_utc=datetime.now(timezone.utc).isoformat(), archive_crc_verified=path.suffix == '.zip')
    save_json(ROOT / 'data/provenance' / (entry['name'] + '.json'), record)
    print(f'Verified {entry["name"]}: {path.stat().st_size:,} bytes', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['all', 'asvspoof2019_la', 'demand'], default='all')
    parser.add_argument('--jobs', type=int, default=2, help='Maximum concurrent file downloads')
    args = parser.parse_args()
    manifest_path = ROOT / 'data/provenance/download_manifest.json'
    entries = json.loads(manifest_path.read_text()) if manifest_path.exists() else discover()
    selected = [e for e in entries if args.only in ('all', e['dataset'])]
    with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, 4))) as executor:
        list(executor.map(download, selected))
    print('Requested dataset downloads are complete and verified.', flush=True)


if __name__ == '__main__':
    main()
