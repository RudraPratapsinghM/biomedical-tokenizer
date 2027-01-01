"""
BUILD_word_freqs_mixed.py -- merge PubMed's existing word frequencies with
Wikipedia's (from COUNT_wiki_word_freqs.py's output) at the correct ratio.

FIX vs. the previous version: that one used max(1, round(count * scale))
-- forcing every Wikipedia word to at least weight 1, even ones whose
true scaled contribution rounds to 0. At this scale factor (~3.16%), any
word occurring under ~16 times in the raw file rounds to under 0.5 --
and with 5.55M unique Wikipedia word types, the vast majority fall in
that long tail. Confirmed: this inflated the achieved Wikipedia fraction
from a derived target of 8.88% to an actual 10.56% -- a ~4.7M-word
excess, matching the estimated number of artificially-floored words
almost exactly.

This version lets sub-0.5 words round to 0 and simply drops them --
which is correct, not a loss: a word that's genuinely rare at the real
target blend ratio SHOULD decompose into smaller, more common subword
pieces rather than claim its own dedicated weight. That's what subword
tokenization is for.

Run with:
    python BUILD_word_freqs_mixed.py
"""

from pathlib import Path

PUBMED_FREQS = Path(r"D:\TRANSFER\P2\00_inputs\corpus\word_freqs_vanilla.tsv")
WIKI_FREQS_RAW = Path(r"D:\TRANSFER\P2\00_inputs\corpus\wiki_word_freqs_raw.tsv")
OUT_PATH = Path(r"D:\TRANSFER\P2\00_inputs\corpus\word_freqs_mixed.tsv")

# Real, known numbers -- not guesses.
FULL_PUBMED_SUBWORD_TOKENS = 8_164_155_271  # from the encoded-corpus manifest
PUBMED_FERTILITY = 1.1253                   # current tokenizer's measured PubMed fertility


def load_tsv_freqs(path, label):
    assert path.exists(), f"Not found: {path}"
    freqs = {}
    bad_lines = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                bad_lines += 1
                continue
            word, count_str = parts
            try:
                freqs[word] = int(count_str)
            except ValueError:
                bad_lines += 1
                continue
    total = sum(freqs.values())
    print(f"{label}: {len(freqs):,} words, {total:,} total weight "
          f"({bad_lines:,} unparseable lines skipped)")
    return freqs, total


def main():
    print("=" * 60)
    print("Loading both frequency tables")
    print("=" * 60)
    pubmed_freqs, pubmed_sample_total = load_tsv_freqs(PUBMED_FREQS, "PubMed (sample)")
    wiki_freqs, wiki_true_total = load_tsv_freqs(WIKI_FREQS_RAW, "Wikipedia (true, full file)")
    print()

    true_pubmed_words = FULL_PUBMED_SUBWORD_TOKENS / PUBMED_FERTILITY
    sampling_fraction = pubmed_sample_total / true_pubmed_words

    print("=" * 60)
    print("Deriving the correct scale (not an assumed target)")
    print("=" * 60)
    print(f"True PubMed word count (derived): {true_pubmed_words:,.0f} "
          f"({FULL_PUBMED_SUBWORD_TOKENS:,} subword tokens / {PUBMED_FERTILITY} fertility)")
    print(f"PubMed sample's true sampling fraction: {sampling_fraction:.4%}")
    print(f"Applying that same fraction to Wikipedia's true total ({wiki_true_total:,})\n")

    target_wiki_total = wiki_true_total * sampling_fraction
    print(f"Wikipedia target weight in the merged sample: {target_wiki_total:,.0f}")

    merged = dict(pubmed_freqs)
    dropped_to_zero = 0
    for word, count in wiki_freqs.items():
        scaled = round(count * sampling_fraction)
        if scaled <= 0:
            dropped_to_zero += 1
            continue  # correctly rare at this ratio -- let it decompose into subwords
        merged[word] = merged.get(word, 0) + scaled

    merged_total = sum(merged.values())
    achieved_wiki_fraction = (merged_total - pubmed_sample_total) / merged_total
    true_wiki_fraction = wiki_true_total / (true_pubmed_words + wiki_true_total)

    print(f"\nWikipedia words dropped (rounded to 0 at this ratio): {dropped_to_zero:,} "
          f"of {len(wiki_freqs):,}")
    print(f"Merged vocabulary: {len(merged):,} unique words, {merged_total:,} total weight")
    print(f"Achieved Wikipedia fraction in merged file: {achieved_wiki_fraction:.3%}")
    print(f"True Wikipedia fraction of the real full corpus:  {true_wiki_fraction:.3%}")
    print("(these two should now match closely -- that's the check)")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for word, count in sorted(merged.items(), key=lambda kv: -kv[1]):
            f.write(f"{word}\t{count}\n")

    print(f"\nWritten: {OUT_PATH}")


if __name__ == "__main__":
    main()
