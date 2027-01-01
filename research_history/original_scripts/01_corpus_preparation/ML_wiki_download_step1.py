"""
ML_wiki_download_step1.py -- Stage 1 of the Wikipedia admixture pipeline (FIXED).

Streams English Wikipedia articles from the official Wikimedia-maintained
Hugging Face dataset, shuffles to avoid alphabetical-title bias, and
writes a target-size plain text file.

FIX vs. the first version: articles were previously separated with a
blank line ("\\n\\n"). Real article text already contains blank lines
internally between paragraphs, so splitting on blank lines later chopped
every article into many fragments (confirmed: 1.6M real articles became
16.9M fragments). This version uses an explicit sentinel line that
cannot occur in normal article text, so boundaries stay unambiguous
downstream.

Requires (one-time, in your Anaconda env):
    pip install datasets

Run with:
    python ML_wiki_download_step1.py
"""

import os
from datasets import load_dataset

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
WIKI_CONFIG = "20231101.en"  # check huggingface.co/datasets/wikimedia/wikipedia
                               # for a newer dated config if you want one

TARGET_GB = 4.0
OUT_DIR = r"D:\TRANSFER\P2\00_inputs\wiki_en"
OUT_FILE = os.path.join(OUT_DIR, "raw.txt")

SHUFFLE_BUFFER = 10_000
SEED = 42
PROGRESS_EVERY = 2_000

# Unambiguous article boundary marker -- must match ARTICLE_SEP_LINE in
# ML_wiki_clean_step1_5.py exactly (minus the surrounding newlines).
ARTICLE_SEP = "\n<<<WIKI_ARTICLE_END>>>\n"
# ---------------------------------------------------------------------


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    target_bytes = int(TARGET_GB * 1024**3)

    print(f"Loading wikimedia/wikipedia config '{WIKI_CONFIG}' (streaming)...")
    ds = load_dataset("wikimedia/wikipedia", WIKI_CONFIG, split="train", streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER)

    written = 0
    n_articles = 0

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for row in ds:
            text = row.get("text", "")
            if not text:
                continue

            # Paranoid guard: if the sentinel somehow appears in real text,
            # neutralize it so it can't be mistaken for a boundary later.
            if ARTICLE_SEP.strip() in text:
                text = text.replace(ARTICLE_SEP.strip(), " ")

            f.write(text + ARTICLE_SEP)
            written += len(text.encode("utf-8"))
            n_articles += 1

            if n_articles % PROGRESS_EVERY == 0:
                print(f"  ...{n_articles:,} articles, {written / 1024**3:.2f} GB written")

            if written >= target_bytes:
                break

    print("\n" + "=" * 60)
    print("DONE -- Stage 1 complete (fixed separator)")
    print(f"Articles written: {n_articles:,}")
    print(f"Total size: {written / 1024**3:.2f} GB")
    print(f"Output file: {OUT_FILE}")
    print("=" * 60)
    print("\nNext: run the matching FIXED ML_wiki_clean_step1_5.py --")
    print("not the previous version, it splits on blank lines.")


if __name__ == "__main__":
    main()
