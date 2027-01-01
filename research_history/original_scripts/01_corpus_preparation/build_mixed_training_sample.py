"""
Build a time-mixed training sample from the full corpus.

The small dev corpus (corpus_moses_vanilla.txt) turned out to be roughly the
OLDEST 4.4% of the full corpus, not a representative sample -- that's why a
tokenizer trained on it did much worse on the real, full-era held-out set.

This builds a new sample, about the same size as the old dev corpus (so
training time stays similar), but scattered evenly across the WHOLE
corpus's chronological span -- same "every Nth line" method already used
for the held-out split, just applied to pick a training sample instead.

Reads ONLY from corpus_train_only.txt (the held-out lines are already
physically removed from that file) -- this never touches or risks leaking
the held-out set.
"""

from pathlib import Path

SOURCE = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_train_only.txt")
OUTPUT = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_train_sample_mixed.txt")

# Confirmed by the held-out split's own report (28,287,530 total - 200,621 held out).
EXPECTED_SOURCE_LINES = 28_086_909
TARGET_SAMPLE = 1_200_000  # similar size to the old dev corpus (1,247,616 lines)


def main():
    if not SOURCE.exists():
        raise SystemExit(f"Not found: {SOURCE}")

    period = max(1, EXPECTED_SOURCE_LINES // TARGET_SAMPLE)
    print(f"Expected source lines: {EXPECTED_SOURCE_LINES:,}")
    print(f"Target sample size: {TARGET_SAMPLE:,}")
    print(f"Taking every {period}th line (line 0, {period}, {period*2}, ...)\n")

    n_total = 0
    n_sampled = 0
    first_sample_line = None
    last_sample_line = None

    with open(SOURCE, "r", encoding="utf-8", errors="replace") as fin, \
         open(OUTPUT, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            n_total += 1
            if i % period == 0:
                fout.write(line)
                n_sampled += 1
                if first_sample_line is None:
                    first_sample_line = i
                last_sample_line = i

            if n_total % 2_000_000 == 0:
                print(f"  {n_total:,} lines scanned...")

    print(f"\nDone. Total source lines scanned: {n_total:,}")
    if n_total != EXPECTED_SOURCE_LINES:
        print(f"WARNING: expected {EXPECTED_SOURCE_LINES:,} lines but scanned {n_total:,}. "
              f"Confirm this is the right file before trusting the sample.")

    print(f"\nSample file: {OUTPUT}")
    print(f"  lines: {n_sampled:,}")
    print(f"  spans from line {first_sample_line:,} to line {last_sample_line:,} "
          f"out of {n_total:,} total -- confirms even spread across all eras")
    print("\nNext: upload this file to Google Drive at")
    print("MyDrive/TRANSFER/tokenizer_ready/corpus_train_sample_mixed.txt")
    print("then retrain the 0-injection tokenizer on it and re-check fertility")
    print("against corpus_heldout_true.txt.")


if __name__ == "__main__":
    main()
