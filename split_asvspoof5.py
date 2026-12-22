"""
Step 1 - Load the ASVspoof 5 eval protocol and split it BY SPEAKER
into a BANK set (~30% of speakers) and a TEST set (~70% of speakers).

Usage (example):
    python split_asvspoof5.py \
        --protocol /path/to/ASVspoof5.eval.track_1.tsv \
        --audio-dir /path/to/flac_E \
        --out-dir splits \
        --bank-frac 0.30 --seed 0 --no-codec

Outputs (in --out-dir):
    bank.csv, test.csv          one row per clip: file, path, speaker, gender, codec, attack, label
    bank_speakers.txt, test_speakers.txt
    summary.txt                 clip counts per attack in bank / test
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

# Column order of ASVspoof5.*.track_1.tsv (space-separated, no header).
COLUMNS = ["speaker", "file", "gender", "codec", "codec_q", "codec_seed",
           "attack_tag", "attack", "key", "tmp"]


def load_protocol(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, dtype=str)
    if df.shape[1] != len(COLUMNS):
        sys.exit(f"Expected {len(COLUMNS)} columns, found {df.shape[1]}. "
                 f"First line: {df.iloc[0].tolist()}  -> adjust COLUMNS.")
    df.columns = COLUMNS
    df["label"] = (df["key"] == "spoof").astype(int)  # 1 = spoof, 0 = bona fide
    df.loc[df["key"] == "bonafide", "attack"] = "bonafide"
    return df


def split_by_speaker(df, bank_frac, seed, max_tries=200):
    """Random speaker split; retry until every class (bonafide + each attack)
    appears in BOTH bank and test."""
    classes = set(df["attack"])
    speakers = np.array(sorted(df["speaker"].unique()))
    rng = np.random.default_rng(seed)
    for t in range(max_tries):
        perm = rng.permutation(speakers)
        n_bank = int(round(bank_frac * len(perm)))
        bank_spk = set(perm[:n_bank])
        is_bank = df["speaker"].isin(bank_spk)
        if set(df.loc[is_bank, "attack"]) == classes and \
           set(df.loc[~is_bank, "attack"]) == classes:
            return df[is_bank].copy(), df[~is_bank].copy(), t + 1
    sys.exit("Could not find a split with every class on both sides; "
             "try another --seed or --bank-frac.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--audio-dir", default="", help="folder with the .flac files")
    ap.add_argument("--out-dir", default="splits")
    ap.add_argument("--bank-frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-codec", action="store_true",
                    help="keep only clips without codec processing (codec == '-')")
    ap.add_argument("--only-available", action="store_true",
                    help="keep only clips whose .flac file is already in --audio-dir")
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="after the speaker split, keep at most N clips per class "
                         "(bonafide and each attack) in bank and in test; 0 = keep all")
    ap.add_argument("--check-audio", action="store_true",
                    help="verify every .flac file exists")
    args = ap.parse_args()

    df = load_protocol(args.protocol)
    print(f"Loaded {len(df):,} clips, {df['speaker'].nunique()} speakers")
    print("Codec values:", df["codec"].value_counts().to_dict())

    if args.no_codec:
        df = df[df["codec"] == "-"].copy()
        print(f"After removing codec clips: {len(df):,} clips")

    if args.only_available:
        have = {f[:-5] for f in os.listdir(args.audio_dir) if f.endswith(".flac")}
        df = df[df["file"].isin(have)].copy()
        print(f"Keeping only clips present in {args.audio_dir}: {len(df):,} clips, "
              f"{df['speaker'].nunique()} speakers")

    df["path"] = [os.path.join(args.audio_dir, f + ".flac") for f in df["file"]]
    if args.check_audio:
        missing = [p for p in df["path"] if not os.path.isfile(p)]
        print(f"Missing audio files: {len(missing)}")
        if missing:
            print("  e.g.", missing[:3])

    bank, test, tries = split_by_speaker(df, args.bank_frac, args.seed)

    # Safety checks
    assert set(bank["speaker"]).isdisjoint(test["speaker"]), "speaker overlap!"
    assert len(bank) + len(test) == len(df)

    if args.max_per_class > 0:
        def cap(part):
            shuffled = part.sample(frac=1.0, random_state=args.seed)
            return shuffled.groupby("attack").head(args.max_per_class)
        bank, test = cap(bank), cap(test)
        print(f"Capped to at most {args.max_per_class} clips per class "
              f"in bank and in test")

    os.makedirs(args.out_dir, exist_ok=True)
    keep = ["file", "path", "speaker", "gender", "codec", "attack", "label"]
    bank[keep].to_csv(os.path.join(args.out_dir, "bank.csv"), index=False)
    test[keep].to_csv(os.path.join(args.out_dir, "test.csv"), index=False)
    for name, part in [("bank", bank), ("test", test)]:
        with open(os.path.join(args.out_dir, f"{name}_speakers.txt"), "w") as f:
            f.write("\n".join(sorted(part["speaker"].unique())) + "\n")

    summary = pd.DataFrame({"bank": bank["attack"].value_counts(),
                            "test": test["attack"].value_counts()}).fillna(0).astype(int)
    summary["bank_%"] = (100 * summary["bank"] / (summary["bank"] + summary["test"])).round(1)
    header = (f"seed={args.seed} (found after {tries} tries)\n"
              f"bank: {len(bank):,} clips, {bank['speaker'].nunique()} speakers\n"
              f"test: {len(test):,} clips, {test['speaker'].nunique()} speakers\n\n")
    text = header + summary.to_string()
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
