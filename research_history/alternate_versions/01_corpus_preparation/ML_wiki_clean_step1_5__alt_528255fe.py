"""
ML_wiki_clean_step1_5.py -- Stage 1.5: filter stub/disambiguation articles,
strip trailing boilerplate section headers, from the raw Wikipedia sample.

Splits on the explicit sentinel line written by the fixed Stage 1 script
(not blank lines -- those occur naturally inside real article text).

NEW in this version: strips trailing empty section headers (References,
External links, See also, etc.) left dangling after the source extraction
already removed their actual content. Found via manual review of the
first run's output -- these showed up as literal "References" /
"External links" text with nothing after them, at the end of a large
fraction of articles (nearly every Wikipedia article has one).

Run with:
    python ML_wiki_clean_step1_5.py
"""

IN_FILE = r"D:\TRANSFER\P2\00_inputs\wiki_en\raw.txt"
OUT_FILE = r"D:\TRANSFER\P2\00_inputs\wiki_en\cleaned.txt"
REVIEW_FILE = r"D:\TRANSFER\P2\00_inputs\wiki_en\cleaned_SAMPLE_FOR_REVIEW.txt"

# Must match ARTICLE_SEP in ML_wiki_download_step1.py (the sentinel,
# as it appears on its own stripped line).
ARTICLE_SEP_LINE = "<<<WIKI_ARTICLE_END>>>"

MIN_CHARS = 500             # drop stub-length articles, checked AFTER boilerplate strip
DISAMBIG_CHECK_CHARS = 300  # only look for "may refer to" near the start
REVIEW_SAMPLE_SIZE = 20     # kept articles to dump for manual spot-check

TRAILING_BOILERPLATE_HEADERS = {
    "references", "external links", "see also", "notes",
    "further reading", "bibliography", "sources", "citations",
}


def strip_trailing_boilerplate(article: str) -> str:
    """Remove dangling empty section headers (and blank lines) from the
    end of an article -- their real content was already stripped by the
    source extraction, leaving just the bare header text."""
    lines = article.split("\n")
    while lines:
        stripped = lines[-1].strip()
        if stripped == "" or stripped.lower() in TRAILING_BOILERPLATE_HEADERS:
            lines.pop()
        else:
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

            article = strip_trailing_boilerplate(article)
            total += 1

            if len(article) < MIN_CHARS:
                dropped_short += 1
                return
            if is_disambig(article):
                dropped_disambig += 1
                return

            fout.write(article + "\n\n")
            kept += 1
            if len(kept_for_review) < REVIEW_SAMPLE_SIZE:
                kept_for_review.append(article[-400:])  # tail this time --
                                                           # the thing we're
                                                           # checking is the END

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
    print("DONE -- Stage 1.5 complete (boilerplate-stripped)")
    print(f"Total articles seen: {total:,}")
    print(f"Kept: {kept:,}")
    print(f"Dropped (too short, <{MIN_CHARS} chars, post-strip): {dropped_short:,}")
    print(f"Dropped (disambiguation-like): {dropped_disambig:,}")
    print(f"Output: {OUT_FILE}")
    print(f"Review sample ({REVIEW_SAMPLE_SIZE} articles, END of article this time): {REVIEW_FILE}")
    print("=" * 60)
    print("\nManual step: confirm no more dangling 'References' / 'External links'")
    print("etc. at the tail of these samples before moving on to Stage 2.")


if __name__ == "__main__":
    main()
