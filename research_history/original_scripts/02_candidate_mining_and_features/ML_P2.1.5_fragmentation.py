"""
ML / P2.1.5 -- Fragmentation Ratio (pieces per word)

Logic UNCHANGED from the fully verified source. ONE deliberate change:
the baseline tokenizer is swapped from sp_vanilla_42k (retired -- trained
on a different, incompatible corpus) to mixed_sample_models/tokenizer_0
(trained on THIS corpus, the time-mixed sample). This avoids reintroducing
the exact corpus-mismatch bug already found and fixed elsewhere this
session, into the one signal that matters most to the ML model.

BEFORE RUNNING: download tokenizer_0's .model file from Drive --
MyDrive/TRANSFER/tokenizer_ready/mixed_sample_models/tokenizer_0/tokenizer.model
-- to the local path set below.

Usage:
    python ML_P2.1.5_fragmentation.py
"""

import re
import time
from pathlib import Path

import pandas as pd
import sentencepiece as spm

SURVIVOR_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.4_scored.tsv")
OUTPUT_TSV = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.5_scored.tsv")
KEEP_LIST_PATH = Path(r"D:\TRANSFER\P2\00_inputs\baselines\KEEP LIST.txt")

# CHANGED from sp_vanilla_42k -- see module docstring for why.
BASELINE_MODEL_PATH = Path(r"D:\TRANSFER\P2\ML\baseline_tokenizer\tokenizer.model")

WORD_SPLIT_RE = re.compile(r"[\s-]+")


def get_words(term: str, shape: str):
    if shape == "reconstructed_hyphen":
        return term.split("-")
    if shape == "reconstructed_charge":
        return [term.rstrip("+")]
    return [w for w in WORD_SPLIT_RE.split(term) if w]


def main():
    print("=" * 60)
    print("ML / P2.1.5 -- Fragmentation Ratio")
    print("=" * 60)

    if not BASELINE_MODEL_PATH.exists():
        print(f"\nERROR: baseline tokenizer not found at {BASELINE_MODEL_PATH}")
        print("Download mixed_sample_models/tokenizer_0/tokenizer.model from Drive first.")
        return

    print(f"\nUsing baseline tokenizer: {BASELINE_MODEL_PATH}")
    sp = spm.SentencePieceProcessor()
    sp.load(str(BASELINE_MODEL_PATH))
    print(f"Loaded. Vocab size: {sp.get_piece_size():,}")

    test = sp.encode(" beta-galactosidase", out_type=str)
    print(f"Sanity check -- ' beta-galactosidase' -> {test}  ({len(test)} pieces)")

    print("\nLoading P2.1.4 survivor table...")
    t0 = time.time()
    df = pd.read_csv(
        SURVIVOR_PATH, sep="\t",
        dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category",
               "domain_specificity": "float64", "npmi": "float64"},
        keep_default_na=False,
        na_values={"domain_specificity": [""], "npmi": [""]},
    )
    df = df[df["term"].astype(str).str.strip() != ""].copy()
    print(f"Loaded {len(df):,} candidates in {time.time()-t0:.0f}s")

    print("\nScoring fragmentation for all candidates...")
    t0 = time.time()

    def frag_count(term: str) -> int:
        return len(sp.encode(" " + term, out_type=str))

    raw_pieces, word_counts = [], []
    for i, (term, shape) in enumerate(zip(df["term"], df["shape"])):
        raw_pieces.append(frag_count(term))
        words = get_words(term, shape)
        word_counts.append(max(len(words), 1))
        if (i + 1) % 1_000_000 == 0:
            print(f"  {i+1:,} / {len(df):,} scored | {time.time()-t0:.0f}s")

    df["fragmentation_pieces"] = raw_pieces
    df["word_count"] = word_counts
    df["fragmentation_ratio"] = df["fragmentation_pieces"] / df["word_count"]
    print(f"Done in {time.time()-t0:.0f}s")

    df.to_csv(OUTPUT_TSV, sep="\t", index=False)
    print(f"\nSaved: {OUTPUT_TSV}  ({OUTPUT_TSV.stat().st_size/1e6:.1f} MB)")

    print("\n" + "=" * 60)
    print("VALIDATION -- spot check")
    print("=" * 60)
    spot_check = ["cell", "insulin", "beta-galactosidase", "il-6",
                  "polymerase chain reaction", "alpha-fetoprotein",
                  "in vitro", "a priori", "patients with"]
    df_idx = df.set_index("term")
    print(f"{'TERM':<28} {'WORDS':>6} {'PIECES':>8} {'RATIO':>8}")
    print("-" * 54)
    for t in spot_check:
        if t in df_idx.index:
            row = df_idx.loc[t]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            print(f"{t:<28} {row['word_count']:>6.0f} {row['fragmentation_pieces']:>8.0f} {row['fragmentation_ratio']:>8.2f}")
        else:
            print(f"{t:<28} NOT in survivor table")

    print("\n" + "=" * 60)
    print("VALIDATION -- KEEP LIST cross-check")
    print("=" * 60)

    def load_keep_list_clean(path):
        terms = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "{" in line or "}" in line or line.endswith(":"):
                    continue
                terms.append(line.lower())
        return terms

    keep_terms = load_keep_list_clean(KEEP_LIST_PATH)
    found = [t for t in keep_terms if t in df_idx.index]
    print(f"KEEP LIST terms found: {len(found)} / {len(keep_terms)}")
    if found:
        ratios = df_idx.loc[found, "fragmentation_ratio"]
        if isinstance(ratios, pd.DataFrame):
            ratios = ratios.iloc[:, 0]
        print(f"KEEP LIST mean fragmentation_ratio: {ratios.mean():.3f}")
    print(f"Overall pool mean fragmentation_ratio: {df['fragmentation_ratio'].mean():.3f}")
    print("\nExpect: KEEP LIST mean notably higher than overall pool mean")
    print("(real protection-worthy terms fragment more than the general pool, pre-elbow-cut).")

    print("\nALL DONE -- P2.1.5_scored.tsv ready. This is the full re-scored candidate")
    print("pool for the ML ranker -- feed it into train_ml_ranker.py's FULL_POOL_PATH")
    print("(point that script at this file instead of the old formula's P2.1.6 output).")


if __name__ == "__main__":
    main()
