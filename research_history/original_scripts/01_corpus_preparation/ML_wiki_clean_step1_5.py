"""
ML_wiki_clean_step1_5.py -- Stage 1.5 + Stage 2 combined: filter stub/
disambiguation articles, cut trailing footer sections (References,
External links, etc.) and the bare category-tag dump that follows them,
and write the final corpus with real <|endoftext|> document boundaries --
ready directly for Stage 3 (Moses normalization), no intermediate step.

FIX vs. the previous version: that one wrote kept articles separated by
a blank line ("\n\n"), which reintroduces the exact ambiguity that broke
the original Stage 1 -- real article text has internal paragraph breaks,
so a later step re-splitting on blank lines would fragment articles
again. This version writes the real <|endoftext|> boundary directly,
closing off that risk instead of passing it downstream.

Splits the INPUT on the sentinel line written by the fixed Stage 1
script (not blank lines -- those occur naturally inside real article text).

Run with:
    python ML_wiki_clean_step1_5.py
"""

IN_FILE = r"D:\TRANSFER\P2\00_inputs\wiki_en\raw.txt"
OUT_FILE = r"D:\TRANSFER\P2\00_inputs\wiki_en\wiki_ready_for_moses.txt"
REVIEW_FILE = r"D:\TRANSFER\P2\00_inputs\wiki_en\cleaned_SAMPLE_FOR_REVIEW.txt"

# Must match ARTICLE_SEP in ML_wiki_download_step1.py (the sentinel,
# as it appears on its own stripped line).
ARTICLE_SEP_LINE = "<<<WIKI_ARTICLE_END>>>"

# The real document boundary token, matching the PubMed corpus convention.
DOC_BOUNDARY = "<|endoftext|>"

MIN_CHARS = 500             # drop stub-length articles, checked AFTER footer cut
DISAMBIG_CHECK_CHARS = 300  # only look for "may refer to" near the start
REVIEW_SAMPLE_SIZE = 20     # kept articles to dump for manual spot-check

FOOTER_SECTION_HEADERS = {
    "references", "external links", "see also", "notes",
    "further reading", "bibliography", "sources", "citations", "footnotes",
}


def strip_footer_sections(article: str) -> str:
    """Cut everything from the first footer-section header to the end --
    this also removes the headerless category-tag dump that always
    follows, since it's everything after the cut point."""
    lines = article.split("\n")
    for i, line in enumerate(lines):
        if line.strip().lower() in FOOTER_SECTION_HEADERS:
            lines = lines[:i]
            break
    return "\n".join(lines).strip()


def is_disambig(article: str) -> bool:
    head = article[:DISAMBIG_CHECK_CHARS].lower()
    return "may refer to" in head


def main():
    buffer_lines = []
    kept = 0
    dropped_short = 0
    dropped_disambig = 0
    total = 0
    kept_for_review = []

    with open(IN_FILE, encoding="utf-8") as fin, open(OUT_FILE, "w", encoding="utf-8") as fout:

        def flush_article():
            nonlocal kept, dropped_short, dropped_disambig, total
            if not buffer_lines:
                return
            article = "\n".join(buffer_lines).strip()
            buffer_lines.clear()
            if not article:
                return

            article = strip_footer_sections(article)
            total += 1

            if len(article) < MIN_CHARS:
                dropped_short += 1
                return
            if is_disambig(article):
                dropped_disambig += 1
                return

            # Real document boundary -- not a blank line. This is what
            # keeps this file safe to feed straight into Moses.
            fout.write(article + "\n" + DOC_BOUNDARY + "\n")
            kept += 1
            if len(kept_for_review) < REVIEW_SAMPLE_SIZE:
                kept_for_review.append(article[-400:])

            if kept % 100_000 == 0:
                print(f"  ...{kept:,} kept so far")

        for line in fin:
            if line.strip() == ARTICLE_SEP_LINE:
                flush_article()
            else:
                buffer_lines.append(line.rstrip("\n"))
        flush_article()

    with open(REVIEW_FILE, "w", encoding="utf-8") as f:
        for i, snippet in enumerate(kept_for_review, 1):
            f.write(f"--- sample {i} (last 400 chars) ---\n{snippet}\n\n")

    print("\n" + "=" * 60)
    print("DONE -- Stage 1.5 + Stage 2 complete")
    print(f"Total articles seen: {total:,}")
    print(f"Kept: {kept:,}")
    print(f"Dropped (too short, <{MIN_CHARS} chars, post-cut): {dropped_short:,}")
    print(f"Dropped (disambiguation-like): {dropped_disambig:,}")
    print(f"Output: {OUT_FILE}")
    print(f"Review sample ({REVIEW_SAMPLE_SIZE} articles, tail check): {REVIEW_FILE}")
    print("=" * 60)
    print("\nThis output has real <|endoftext|> document boundaries --")
    print("ready for moses_preprocess_v3_parallel.py directly (Stage 3).")
    print("No separate Stage 2 needed.")


if __name__ == "__main__":
    main()
