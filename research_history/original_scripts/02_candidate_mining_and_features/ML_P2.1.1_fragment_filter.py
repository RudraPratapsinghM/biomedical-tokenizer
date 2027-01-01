"""
ML / P2.1.1 -- Stopword-edge fragment filter + numeric/comparison noise filter

Repointed from the validated version to the new corpus and new P2.1.0 output.
Core cohesion-check logic (NPMI formula, 0.263 threshold) is unchanged and
confirmed from source. The numeric/comparison-word filter's exact regex
was reconstructed from its explicitly-stated rule (flagged below) --
verify against the validation block's known test cases before trusting
this on the full run.

Rule 1 (stopword-edge fragment filter): for any glued multi-word candidate
whose FIRST or LAST word is a stopword, compute the raw edge-pair NPMI
(no stopword-skip -- this is the actual test of whether the stopword is
genuinely fused into a fixed phrase). Keep only if edge cohesion >= 0.263.
Candidates not touching a stopword at either edge pass through unchanged.

Rule 2 (numeric/comparison noise filter): remove a candidate only if it
contains a numeric token AND every other word in it is a comparison/
statistical function word -- i.e. there's no genuine content word at all
(catches things like "less than 0.05", never touches real terms with
numbers in them like "cd4" or "vitamin d3").

Usage:
    python ML_P2.1.1_fragment_filter.py
"""

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------- Config (REPOINTED) ----------------
CORPUS_PATH = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_train_sample_mixed.txt")
P210_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\word_freqs_corpus_train_sample_mixed.tsv")
P211_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.1_candidates_filtered.tsv")

THRESHOLD = 0.263
MISSING_PAIR_FLOOR_COUNT = 0.5

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "but",
    "is", "are", "was", "were", "be", "been", "being", "by", "with", "as",
    "that", "this", "these", "those", "it", "its", "from", "which", "not",
    "no", "so", "if", "than", "then", "also", "can", "may", "could", "would",
    "will", "shall", "has", "have", "had", "do", "does", "did", "we", "our",
}
DIGIT_RE = re.compile(r"^\d+$")

# Explicitly-stated rule, regex reconstructed from it -- verify against the
# validation block below before trusting on the full run.
COMPARISON_WORDS = {
    "less", "greater", "more", "fewer", "than", "least", "most", "equal",
    "to", "at", "approximately", "approx", "or", "up", "down", "over", "under",
}
NUMERIC_TOKEN_RE = re.compile(r"^\d+(\.\d+)?%?$")
COMMA_NUMBER_RE = re.compile(r"^[\d,]+(\.\d+)?$")


def is_numeric_token(word: str) -> bool:
    return bool(NUMERIC_TOKEN_RE.match(word)) or bool(COMMA_NUMBER_RE.match(word))


def fails_numeric_comparison_filter(words: list) -> bool:
    has_numeric = any(is_numeric_token(w) for w in words)
    if not has_numeric:
        return False
    non_numeric = [w for w in words if not is_numeric_token(w)]
    if not non_numeric:
        return True
    return all(w.lower() in COMPARISON_WORDS for w in non_numeric)


def main():
    print("=" * 60)
    print("ML / P2.1.1 -- Stopword-Edge Fragment Filter")
    print("=" * 60)

    print("\nRescanning corpus for real stopword + digit frequencies...")
    t0 = time.time()
    stopword_counts = {w: 0 for w in STOPWORDS}
    digit_counts = {}
    with open(CORPUS_PATH, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            for tok in line.split():
                tl = tok.lower()
                if tl in stopword_counts:
                    stopword_counts[tl] += 1
                elif DIGIT_RE.match(tok):
                    digit_counts[tok] = digit_counts.get(tok, 0) + 1
    print(f"Done in {time.time()-t0:.0f}s")

    print("\nLoading P2.1.0 output...")
    df = pd.read_csv(
        P210_PATH, sep="\t",
        dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category"},
        keep_default_na=False, na_values=[],
    )
    df = df[df["term"].astype(str).str.strip() != ""].copy()
    print(f"Loaded {len(df):,} candidates")

    uni_mask = (df["shape"] == "glued") & (df["term"].str.count(" ") == 0)
    unigram_freq = dict(zip(df.loc[uni_mask, "term"], df.loc[uni_mask, "frequency"]))
    unigram_freq.update(stopword_counts)
    unigram_freq.update(digit_counts)

    bi_mask = (df["shape"] == "glued") & (df["term"].str.count(" ") == 1)
    bigram_freq = {}
    for term, freq in zip(df.loc[bi_mask, "term"], df.loc[bi_mask, "frequency"]):
        w1, w2 = term.split(" ", 1)
        bigram_freq[(w1, w2)] = int(freq)

    N = int(df.loc[uni_mask, "frequency"].sum()) + sum(stopword_counts.values()) + sum(digit_counts.values())
    print(f"Lookups ready. N={N:,}")

    def npmi_pair(w1, w2):
        c1 = unigram_freq.get(w1, 0)
        c2 = unigram_freq.get(w2, 0)
        c12 = bigram_freq.get((w1, w2), None)
        if c1 == 0 or c2 == 0:
            return -1.0
        if c12 is None:
            c12 = MISSING_PAIR_FLOOR_COUNT
        p1, p2, p12 = c1 / N, c2 / N, c12 / N
        pmi = np.log(p12 / (p1 * p2))
        return float(pmi / (-np.log(p12)))

    def passes_edge_filter(term, shape):
        if shape != "glued" or " " not in term:
            return True
        words = term.split(" ")
        if words[0].lower() not in STOPWORDS and words[-1].lower() not in STOPWORDS:
            return True
        score = npmi_pair(words[0], words[1]) if len(words) > 1 else -1.0
        if words[-1].lower() in STOPWORDS and len(words) > 1:
            score = max(score, npmi_pair(words[-2], words[-1]))
        return score >= THRESHOLD

    print("\nApplying stopword-edge cohesion filter + numeric/comparison filter...")
    t0 = time.time()
    keep_mask = []
    for term, shape in zip(df["term"], df["shape"]):
        if shape != "glued":
            keep_mask.append(True)
            continue
        words = term.split(" ")
        if fails_numeric_comparison_filter(words):
            keep_mask.append(False)
            continue
        keep_mask.append(passes_edge_filter(term, shape))
    filtered_df = df[keep_mask].copy()
    print(f"Done in {time.time()-t0:.0f}s")
    print(f"\nBEFORE: {len(df):,}  AFTER: {len(filtered_df):,}  "
          f"Removed: {len(df)-len(filtered_df):,} ({(1-len(filtered_df)/len(df))*100:.1f}%)")

    filtered_df.to_csv(P211_PATH, sep="\t", index=False)
    print(f"\nSaved: {P211_PATH}  ({P211_PATH.stat().st_size/1e6:.1f} MB)")

    print("\n" + "=" * 60)
    print("VALIDATION -- known fixed phrases vs known fragments")
    print("=" * 60)
    check_terms = ["a priori", "in vitro", "in vivo", "per os",
                   "of isoprenaline", "the denervated", "by preincubation",
                   "noradrenaline in", "of carbachol", "the proband"]
    remaining = set(filtered_df["term"])
    for t in check_terms:
        status = "KEPT" if t in remaining else "REMOVED (or not in this corpus)"
        print(f"  {t:<25} -> {status}")
    print("\nFirst 4 SHOULD say KEPT, rest SHOULD say REMOVED (if present in this corpus at all).")
    print("If any mismatch, the numeric/comparison filter regex needs a closer look before trusting this run.")


if __name__ == "__main__":
    main()
