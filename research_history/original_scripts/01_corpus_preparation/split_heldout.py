"""
Split the full corpus into a train file and a held-out file, PHYSICALLY.

Why physical, not skip-at-read: on the smaller dev corpus, "held-out" lines
were only skipped when reading for evaluation, not removed from the training
file. Training silently used all lines anyway, including the "held-out"
ones. This script avoids that: held-out lines are written to a separate
file and never appear in the train file at all.

Why scattered, not one block: chunk 30 of this corpus read like modern
research while the very first lines read like 1970s abstracts, so the file
appears to be ordered old-to-new. A single contiguous held-out block would
only test one era. This picks every Nth line instead, spread evenly from
the first line to the last, so the held-out set covers the whole span.

TARGET_HELDOUT is the aim, not an exact guarantee -- the actual count will
land close to it, and this script tells you exactly what it got.
"""

from pathlib import Path

CORPUS = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_moses.txt")
TRAIN_OUT = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_train_only.txt")
HELDOUT_OUT = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_heldout_true.txt")

# Confirmed by the Stage 3 report's own line-count check (input=output=28,287,530).
# The script still verifies the real count as it goes and warns if this is off.
EXPECTED_TOTAL_LINES = 28_287_530
TARGET_HELDOUT = 200_000


def main():
    if not CORPUS.exists():
        raise SystemExit(f"Not found: {CORPUS}")

    period = max(1, EXPECTED_TOTAL_LINES // TARGET_HELDOUT)
    print(f"Expected total lines: {EXPECTED_TOTAL_LINES:,}")
    print(f"Target held-out lines: {TARGET_HELDOUT:,}")
    print(f"Taking every {period}th line for held-out (line 0, {period}, {period*2}, ...)\n")

    n_total = 0
    n_train = 0
    n_heldout = 0
    first_heldout_line = None
    last_heldout_line = None

    with open(CORPUS, "r", encoding="utf-8", errors="replace") as fin, \
         open(TRAIN_OUT, "w", encoding="utf-8") as ftrain, \
         open(HELDOUT_OUT, "w", encoding="utf-8") as fheld:
        for i, line in enumerate(fin):
            n_total += 1
            if i % period == 0:
                fheld.write(line)
                n_heldout += 1
                if first_heldout_line is None:
                    first_heldout_line = i
                last_heldout_line = i
            else:
                ftrain.write(line)
                n_train += 1

            if n_total % 2_000_000 == 0:
                print(f"  {n_total:,} lines processed...")

    print(f"\nDone. Total lines read: {n_total:,}")
    if n_total != EXPECTED_TOTAL_LINES:
        print(f"WARNING: expected {EXPECTED_TOTAL_LINES:,} lines but read {n_total:,}. "
              f"Confirm this is the right file before trusting the split.")

    print(f"\nTrain file:    {TRAIN_OUT}")
    print(f"  lines: {n_train:,}")
    print(f"Held-out file: {HELDOUT_OUT}")
    print(f"  lines: {n_heldout:,}  ({n_heldout/n_total*100:.2f}% of corpus)")
    print(f"  spans from line {first_heldout_line:,} to line {last_heldout_line:,} "
          f"out of {n_total:,} total -- confirms even spread start to end")

    if n_train + n_heldout != n_total:
        print("\nERROR: train + held-out does not equal total. Something is wrong -- do not use these files.")
    else:
        print("\nOK: train + held-out == total lines. No line is in both files and none was dropped.")


if __name__ == "__main__":
    main()
