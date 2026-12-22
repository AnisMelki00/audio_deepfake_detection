"""
Step 2 - Extract ONLY the bank + test clips from the ASVspoof 5 eval archives.

Each flac_E_*.tar (~8.5 GB) is streamed from Zenodo and read on the fly:
the archive is never saved to disk, only the needed .flac files are written.

Usage (example, in Colab):
    python extract_audio.py \
        --splits-dir /content/drive/MyDrive/asvspoof5_rag/splits \
        --out-dir   /content/drive/MyDrive/asvspoof5_rag/audio

Re-running is safe: finished archives are skipped (a marker file is kept in
--out-dir) and files already extracted are not written again.
Use --archives aa ab to process only some archives (e.g. one per session).
"""
import argparse
import os
import shutil
import subprocess
import tarfile
import time

import pandas as pd

URL = "https://zenodo.org/records/14498691/files/flac_E_{}.tar?download=1"
PARTS = ["aa", "ab", "ac", "ad", "ae", "af", "ag", "ah", "ai", "aj"]


def open_source(part, local_dir):
    """Stream the archive from Zenodo through wget, or read a local copy."""
    if local_dir:
        return open(os.path.join(local_dir, f"flac_E_{part}.tar"), "rb"), None
    # wget -O- writes the download to stdout; tarfile reads it as a stream.
    proc = subprocess.Popen(
        ["wget", "-q", "--tries=5", "--retry-connrefused", "--waitretry=10",
         "-O", "-", URL.format(part)],
        stdout=subprocess.PIPE, bufsize=1 << 20)
    return proc.stdout, proc


def extract_part(part, needed, out_dir, local_dir):
    src, resp = open_source(part, local_dir)
    found = skipped = seen = 0
    t0 = time.time()
    error = None
    try:
        with tarfile.open(fileobj=src, mode="r|") as tar:   # "r|" = streaming read
            for member in tar:
                if not member.isfile():
                    continue
                seen += 1
                name = os.path.basename(member.name)        # e.g. E_0004567.flac
                if name not in needed:
                    continue
                dest = os.path.join(out_dir, name)
                if os.path.exists(dest):
                    skipped += 1
                    continue
                with tar.extractfile(member) as f, open(dest + ".part", "wb") as g:
                    shutil.copyfileobj(f, g)
                os.replace(dest + ".part", dest)            # no half-written files
                found += 1
                if found % 2000 == 0:
                    print(f"  {part}: {found} extracted ...", flush=True)
    except (tarfile.TarError, OSError) as e:
        error = e
    src.close()
    code = resp.wait() if resp is not None else 0
    if error is not None or code != 0:
        raise RuntimeError(f"[{part}] download/extract failed (wget exit code {code}, "
                           f"error: {error}). Re-run to retry; files already "
                           f"extracted are kept.")
    mins = (time.time() - t0) / 60
    print(f"[{part}] files in archive: {seen:,} | extracted: {found:,} | "
          f"already there: {skipped:,} | {mins:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--splits-dir", help="keep the clips listed in bank.csv and test.csv")
    src.add_argument("--protocol", help="keep every UNCODED clip of this protocol file "
                                        "(use this to extract first and split afterwards)")
    ap.add_argument("--out-dir", required=True, help="where the .flac files are written")
    ap.add_argument("--archives", nargs="*", default=PARTS, help="which parts, e.g. aa ab")
    ap.add_argument("--local-tar-dir", default="", help="read archives from disk instead of Zenodo")
    args = ap.parse_args()

    if args.protocol:
        proto = pd.read_csv(args.protocol, sep=r"\s+", header=None, dtype=str)
        files = proto.loc[proto[3] == "-", 1]          # column 4 = CODEC, "-" = none
        label = "uncoded clips in protocol"
    else:
        files = pd.concat([pd.read_csv(os.path.join(args.splits_dir, f"{s}.csv"))
                           for s in ("bank", "test")])["file"]
        label = "clips needed (bank + test)"
    needed = {f + ".flac" for f in files}
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{label}: {len(needed):,}")

    for part in args.archives:
        marker = os.path.join(args.out_dir, f".done_{part}")
        if os.path.exists(marker):
            print(f"[{part}] already done, skipping")
            continue
        print(f"[{part}] streaming ...", flush=True)
        extract_part(part, needed, args.out_dir, args.local_tar_dir)
        open(marker, "w").close()

    have = {f for f in os.listdir(args.out_dir) if f.endswith(".flac")}
    missing = needed - have
    print(f"\nTotal on disk: {len(have & needed):,} / {len(needed):,} {label}")
    if args.protocol:
        return              # extract-first mode: only the processed archives matter
    if missing:
        print(f"Missing: {len(missing):,} (normal until all 10 archives are processed)")
        with open(os.path.join(args.out_dir, "missing.txt"), "w") as f:
            f.write("\n".join(sorted(missing)) + "\n")


if __name__ == "__main__":
    main()
