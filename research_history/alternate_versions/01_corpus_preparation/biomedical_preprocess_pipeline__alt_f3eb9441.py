"""
Biomedical Corpus Preprocessing Pipeline  v2
=============================================
Single overnight pipeline producing a tokenizer-ready corpus.

What it does in one pass:
  1. Abbreviation expansion table extraction
  2. Title / abstract structure tagging   (<|title|> <|abstract|>)
  3. Translated abstract tagging          (<|translated|>)
  4. Section-type token injection         (<|background|> etc.)
  5. Final preseed file from KEEP/BLOCK lists

What it does NOT do (deliberately):
  - Numerical normalisation  — dropped entirely. Numbers carry precise
    biomedical meaning (pH, EC numbers, doses, isotope labels).
    BPE learns numeric patterns naturally from frequency.

Special tokens:
  <|endoftext|>    document boundary
  <|pad|>          padding
  <|unk|>          unknown
  <|title|>        before the title
  <|abstract|>     before the body text
  <|translated|>   foreign-journal / translated abstract
  <|background|>   structured abstract BACKGROUND section
  <|methods|>      structured abstract METHODS section
  <|results|>      structured abstract RESULTS section
  <|conclusions|>  structured abstract CONCLUSIONS section

Usage (Windows):
  python biomedical_preprocess_pipeline.py ^
      --corpus      D:\\TRANSFER\\pubmed_cleaned\\corpus_200m_cleaned.txt ^
      --output_dir  D:\\TRANSFER\\tokenizer_ready ^
      --preseed_raw D:\\TRANSFER\\ngram_analysis\\special_tokens_preseed.txt ^
      --keep_list   D:\\TRANSFER\\KEEP_LIST.txt ^
      --block_list  D:\\TRANSFER\\BLOCK_LIST.txt

Outputs:
  corpus_preprocessed.txt   tokenizer training corpus
  abbreviations.json        auto-extracted abbreviation table (review this)
  special_tokens.txt        special token list for tokenizer config
  preseed_final.txt         warm-start vocabulary for tokenizer trainer
  pipeline_report.txt       full stats on every transformation applied
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path


# ── Special tokens ─────────────────────────────────────────────────────────────
# No numerical tokens — dropped in v2.

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|unk|>",
    "<|title|>",
    "<|abstract|>",
    "<|translated|>",
    "<|background|>",
    "<|methods|>",
    "<|results|>",
    "<|conclusions|>",
]


# ── Section label patterns ─────────────────────────────────────────────────────

SECTION_PATTERNS = [
    (re.compile(
        r'\b(BACKGROUND|INTRODUCTION|AIM|OBJECTIVE|OBJECTIVES|PURPOSE|CONTEXT)'
        r'[\s]*:[\s]*',
        re.IGNORECASE
    ), "<|background|> "),

    (re.compile(
        r'\b(METHODS?|METHODOLOGY|MATERIALS?\s+AND\s+METHODS?'
        r'|PATIENTS?\s+AND\s+METHODS?|STUDY\s+DESIGN|DESIGN|PROCEDURE)'
        r'[\s]*:[\s]*',
        re.IGNORECASE
    ), "<|methods|> "),

    (re.compile(
        r'\b(RESULTS?|FINDINGS?|OUTCOMES?|OBSERVATIONS?)'
        r'[\s]*:[\s]*',
        re.IGNORECASE
    ), "<|results|> "),

    (re.compile(
        r'\b(CONCLUSIONS?|SUMMARY|INTERPRETATION|IMPLICATIONS?|SIGNIFICANCE)'
        r'[\s]*:[\s]*',
        re.IGNORECASE
    ), "<|conclusions|> "),
]


# ── Abbreviation extraction ────────────────────────────────────────────────────
# Pattern: "full term (ABBREV)"
# ABBREV must be 2-8 uppercase letters/digits/hyphens.

ABBREV_PATTERN = re.compile(
    r"([A-Za-z][a-zA-Z\s\-']{3,60}?)\s*\(([A-Z][A-Z0-9\-]{1,7})\)"
)

# Leading noise words to strip from extracted expansions
_EXPANSION_STRIP = re.compile(
    r"^(the|a|an|of|with|for|and|or|in|s|s'|'s)\s+",
    re.IGNORECASE
)

# Abbreviations to reject even if pattern matches
ABBREV_BLOCKLIST = {
    # Roman numerals
    "I", "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI",
    # Single letters
    "A", "B", "C", "D", "E", "F", "G", "H",
    # Latin / generic
    "VS", "IE", "EG", "ET", "AL", "SEE", "FIG", "NB",
    # Geography
    "USA", "UK", "US", "EU", "UN",
    # Pure stats symbols (kept as vocab tokens, not as expansions)
    "CI", "SD", "SE", "OR", "RR", "HR", "AUC",
}

def clean_expansion(raw):
    """
    Clean a raw abbreviation expansion string.
    - Strip leading articles and possessive fragments ('s disease -> disease)
    - Normalise whitespace
    - Strip leading/trailing punctuation
    """
    text = raw.strip().strip("'\".,;:-")
    # Strip possessive fragments: "s disease" -> "disease"
    # These appear when the pattern eats "Alzheimer's" -> "Alzheimer" + "s disease"
    text = _EXPANSION_STRIP.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

def extract_abbreviations(text, abbrev_counter):
    """Extract (ABBREV, expansion) pairs from one document."""
    for match in ABBREV_PATTERN.finditer(text):
        raw_expansion = match.group(1)
        abbrev        = match.group(2).strip()

        if abbrev in ABBREV_BLOCKLIST:
            continue
        if len(abbrev) < 2:
            continue

        expansion = clean_expansion(raw_expansion)

        # Must have at least 2 words in expansion
        words = expansion.split()
        if len(words) < 2 or len(words) > 8:
            continue

        # Expansion words should be mostly alphabetic
        alpha_words = [w for w in words if w.isalpha()]
        if len(alpha_words) < 1:
            continue

        abbrev_counter[(abbrev, expansion)] += 1


# ── Title / abstract splitting ─────────────────────────────────────────────────

def split_title_abstract(text):
    """
    Split a PubMed abstract line into (title, body, is_translated).

    Formats seen in corpus:
      [Translated title]. Body text...
      Title sentence. Body text...
      Body text only (no clear title boundary).

    Returns:
      title_part    str  (may be empty)
      body_part     str
      is_translated bool
    """
    text = text.strip()
    is_translated = False

    # ── Bracketed translated title: [Title text]. Body ────────────────────────
    bracketed = re.match(r'^(\[.+?\]\.?\s*)(.*)', text, re.DOTALL)
    if bracketed:
        title_part = bracketed.group(1).strip()
        body_part  = bracketed.group(2).strip()
        is_translated = True
        return title_part, body_part, is_translated

    # ── Plain title: first sentence if it ends before 120 chars ───────────────
    # Look for ". " followed by uppercase after at least 30 chars
    match = re.search(r'(?<=.{30})\.\s+(?=[A-Z])', text)
    if match and match.start() < 200:
        title_part = text[:match.start() + 1].strip()
        body_part  = text[match.end():].strip()
        return title_part, body_part, is_translated

    # ── Cannot split cleanly — treat whole line as abstract body ───────────────
    return "", text, is_translated


# ── Section token injection ────────────────────────────────────────────────────

def inject_section_tokens(text):
    """Replace structured abstract section labels with special tokens."""
    for pattern, replacement in SECTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


# ── Whitespace normalisation ───────────────────────────────────────────────────

_MULTI_SPACE = re.compile(r' {2,}')

def clean_whitespace(text):
    """Collapse multiple spaces to one, strip ends."""
    return _MULTI_SPACE.sub(' ', text).strip()


# ── Preseed builder ────────────────────────────────────────────────────────────

def load_list_file(path):
    """
    Load a KEEP or BLOCK list file — handles the free-form format.
    Returns a set of tokens preserving original case.
    """
    tokens = set()
    if not path or not Path(path).exists():
        return tokens

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    # Strip section headers (lines ending with :{ or just {)
    content = re.sub(r'^[A-Za-z][^\n]*:\s*\{', '', content, flags=re.MULTILINE)
    content = re.sub(r'^\s*\{', '', content, flags=re.MULTILINE)
    content = content.replace('}', '')

    # Strip descriptive label lines (mixed case sentences, not tokens)
    content = re.sub(r'^(?:Borderline|IMPOTAINT|IMPORTANT|keep |bloked |block|BLOKED|KEEP|BLOCK)[^\n]*$',
                     '', content, flags=re.MULTILINE | re.IGNORECASE)

    # Strip report formatting lines
    content = re.sub(r'^[─=\s]{3,}.*$', '', content, flags=re.MULTILINE)

    # Strip lines that are pure numbers (frequency counts from reports)
    content = re.sub(r'^\s*\d+\s*$', '', content, flags=re.MULTILINE)

    for line in content.splitlines():
        # Split columnar entries (2+ spaces between items)
        parts = re.split(r'\s{2,}', line)
        for part in parts:
            part = part.strip().strip("'\"")
            # Skip if looks like a frequency count leftover
            if part and len(part) >= 2 and not part.isdigit():
                tokens.add(part)

    return tokens


def build_preseed(preseed_raw_path, keep_path, block_path, output_path):
    """
    Build final preseed file:
      1. Special tokens  (always first, always kept)
      2. Keep list tokens  (curated by hand)
      3. Raw miner preseed tokens  (filtered by block list)
    Deduplicates preserving order.
    """
    keep_tokens  = load_list_file(keep_path)
    block_tokens = load_list_file(block_path)
    block_lower  = {t.lower() for t in block_tokens}

    seen   = set()
    final  = []

    def add(tok):
        key = tok.lower().strip()
        if key and key not in seen:
            seen.add(key)
            final.append(tok)

    # 1. Special tokens
    for tok in SPECIAL_TOKENS:
        add(tok)

    # 2. Curated keep list
    for tok in sorted(keep_tokens):
        if tok.lower() not in block_lower:
            add(tok)

    # 3. Raw miner preseed
    if preseed_raw_path and Path(preseed_raw_path).exists():
        with open(preseed_raw_path, "r", encoding="utf-8") as f:
            for line in f:
                tok = line.strip()
                if tok and not tok.startswith("#"):
                    if tok.lower() not in block_lower:
                        add(tok)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Biomedical Tokenizer Pre-seed Vocabulary  v2\n")
        f.write(f"# Generated : {datetime.now().isoformat()}\n")
        f.write(f"# Tokens    : {len(final)}\n")
        f.write("# Sections  : special tokens | curated keep list | miner output\n#\n")
        for tok in final:
            f.write(tok + "\n")

    return final


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run_pipeline(corpus_path, output_dir,
                 preseed_raw_path, keep_path, block_path):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  Biomedical Corpus Preprocessing Pipeline  v2")
    print(f"  Input : {corpus_path}")
    print(f"  Output: {output_dir}")
    print(f"{'='*65}\n")

    t0 = time.time()

    print("  Counting lines...")
    with open(corpus_path, "rb") as f:
        total_lines = sum(1 for _ in f)
    print(f"  Lines: {total_lines:,}\n")

    stats = {
        "docs_total":        0,
        "docs_translated":   0,
        "docs_with_title":   0,
        "docs_with_body":    0,
        "docs_background":   0,
        "docs_methods":      0,
        "docs_results":      0,
        "docs_conclusions":  0,
        "abbrevs_extracted": 0,
    }

    abbrev_counter = Counter()
    output_path    = output_dir / "corpus_preprocessed.txt"
    LOG_EVERY      = 200_000

    print("  Processing corpus...")

    with open(corpus_path, "r", encoding="utf-8", errors="replace") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line_i, line in enumerate(fin):
            text = line.strip()
            if not text:
                continue

            stats["docs_total"] += 1

            # ── 1. Extract abbreviations (on raw text before any transforms) ──
            extract_abbreviations(text, abbrev_counter)

            # ── 2. Split title from abstract body ─────────────────────────────
            title_part, body_part, is_translated = split_title_abstract(text)

            # ── 3. Inject section tokens into body ────────────────────────────
            if body_part:
                body_part = inject_section_tokens(body_part)
                if "<|background|>" in body_part: stats["docs_background"] += 1
                if "<|methods|>"    in body_part: stats["docs_methods"]    += 1
                if "<|results|>"    in body_part: stats["docs_results"]    += 1
                if "<|conclusions|>"in body_part: stats["docs_conclusions"]+= 1

            # ── 4. Clean whitespace ───────────────────────────────────────────
            if title_part: title_part = clean_whitespace(title_part)
            if body_part:  body_part  = clean_whitespace(body_part)

            # ── 5. Assemble final document ────────────────────────────────────
            parts = []

            if is_translated:
                parts.append("<|translated|>")
                stats["docs_translated"] += 1

            if title_part:
                parts.append("<|title|>")
                parts.append(title_part)
                stats["docs_with_title"] += 1

            if body_part:
                parts.append("<|abstract|>")
                parts.append(body_part)
                stats["docs_with_body"] += 1
            elif not title_part:
                parts.append("<|abstract|>")
                parts.append(clean_whitespace(text))

            fout.write(" ".join(parts) + "\n")

            # ── Progress ──────────────────────────────────────────────────────
            if stats["docs_total"] % LOG_EVERY == 0:
                elapsed = time.time() - t0
                rate    = stats["docs_total"] / elapsed if elapsed > 0 else 1
                eta     = str(timedelta(seconds=int((total_lines - line_i) / rate)))
                pct     = line_i / total_lines * 100
                print(f"  {stats['docs_total']:>10,} docs | {pct:.1f}% | ETA: {eta}")

    elapsed = time.time() - t0
    print(f"\n  Corpus processing done in {str(timedelta(seconds=int(elapsed)))}")

    # ── Abbreviation table ─────────────────────────────────────────────────────

    print("\n  Building abbreviation table...")

    # For each abbreviation keep only the most common expansion
    abbrev_by_abbr = {}
    for (abbrev, expansion), count in abbrev_counter.items():
        if count < 3:
            continue
        if abbrev not in abbrev_by_abbr or abbrev_by_abbr[abbrev][1] < count:
            abbrev_by_abbr[abbrev] = (expansion, count)

    abbrev_table = {
        abbr: {"expansion": exp, "count": cnt}
        for abbr, (exp, cnt) in sorted(
            abbrev_by_abbr.items(),
            key=lambda x: x[1][1],
            reverse=True
        )
    }

    abbrev_path = output_dir / "abbreviations.json"
    with open(abbrev_path, "w", encoding="utf-8") as f:
        json.dump(abbrev_table, f, indent=2, ensure_ascii=False)

    stats["abbrevs_extracted"] = len(abbrev_table)
    print(f"  Saved: {abbrev_path.name}  ({len(abbrev_table):,} abbreviations)")

    # ── Special tokens file ────────────────────────────────────────────────────

    special_path = output_dir / "special_tokens.txt"
    with open(special_path, "w", encoding="utf-8") as f:
        f.write("# Special tokens for biomedical BPE tokenizer  v2\n")
        f.write(f"# Generated: {datetime.now().isoformat()}\n#\n")
        for tok in SPECIAL_TOKENS:
            f.write(tok + "\n")
    print(f"  Saved: {special_path.name}  ({len(SPECIAL_TOKENS)} tokens)")

    # ── Final preseed ──────────────────────────────────────────────────────────

    print("\n  Building final preseed file...")
    preseed_path  = output_dir / "preseed_final.txt"
    final_preseed = build_preseed(
        preseed_raw_path, keep_path, block_path, preseed_path
    )
    print(f"  Saved: {preseed_path.name}  ({len(final_preseed):,} tokens)")

    # ── Pipeline report ────────────────────────────────────────────────────────

    report_path = output_dir / "pipeline_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        W = 65
        def row(k, v): f.write(f"  {k:<42} {str(v):>16}\n")

        f.write("=" * W + "\n")
        f.write("  PREPROCESSING PIPELINE REPORT  v2\n")
        f.write(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * W + "\n\n")

        f.write("── INPUT ────────────────────────────────────────────────\n")
        row("Source corpus",   Path(corpus_path).name)
        row("Total documents", f"{stats['docs_total']:,}")
        f.write("\n")

        f.write("── STRUCTURE TOKENS ─────────────────────────────────────\n")
        row("Docs with <|title|>",
            f"{stats['docs_with_title']:,} "
            f"({stats['docs_with_title']/stats['docs_total']*100:.1f}%)")
        row("Docs with <|abstract|>",
            f"{stats['docs_with_body']:,} "
            f"({stats['docs_with_body']/stats['docs_total']*100:.1f}%)")
        row("Docs with <|translated|>",
            f"{stats['docs_translated']:,} "
            f"({stats['docs_translated']/stats['docs_total']*100:.1f}%)")
        f.write("\n")

        f.write("── SECTION TOKENS ───────────────────────────────────────\n")
        for key, label in [
            ("docs_background",  "<|background|>"),
            ("docs_methods",     "<|methods|>"),
            ("docs_results",     "<|results|>"),
            ("docs_conclusions", "<|conclusions|>"),
        ]:
            n = stats[key]
            row(f"Docs with {label}",
                f"{n:,} ({n/stats['docs_total']*100:.1f}%)")
        f.write("\n")

        f.write("── NOTE: NUMERICAL NORMALISATION ────────────────────────\n")
        f.write("  Dropped in v2. Numbers left as-is.\n")
        f.write("  Reason: pH, EC numbers, doses, isotope labels carry\n")
        f.write("  precise meaning. BPE learns numeric patterns from freq.\n")
        f.write("\n")

        f.write("── ABBREVIATION TABLE ───────────────────────────────────\n")
        row("Unique abbreviations extracted", f"{stats['abbrevs_extracted']:,}")
        f.write("  Review abbreviations.json before tokenizer training.\n")
        f.write("\n")

        f.write("── OUTPUT FILES ─────────────────────────────────────────\n")
        f.write("  corpus_preprocessed.txt   tokenizer training corpus\n")
        f.write("  abbreviations.json        review this manually\n")
        f.write("  special_tokens.txt        10 special tokens\n")
        f.write("  preseed_final.txt         warm-start vocabulary\n")
        f.write("\n")

        f.write("── TOP 50 ABBREVIATIONS FOUND ───────────────────────────\n")
        for abbr, data in list(abbrev_table.items())[:50]:
            f.write(f"  {abbr:<12} {data['count']:>8,}  {data['expansion']}\n")

        f.write(f"\n{'='*W}\n")
        f.write(f"  Total time: {str(timedelta(seconds=int(elapsed)))}\n")
        f.write(f"{'='*W}\n")

    print(f"  Saved: {report_path.name}")

    # ── Summary ────────────────────────────────────────────────────────────────

    print(f"\n{'='*65}")
    print(f"  DONE in {str(timedelta(seconds=int(elapsed)))}")
    print(f"  Docs processed  : {stats['docs_total']:,}")
    print(f"  Translated docs : {stats['docs_translated']:,}")
    print(f"  Section tokens  : background={stats['docs_background']:,} "
          f"methods={stats['docs_methods']:,} "
          f"results={stats['docs_results']:,} "
          f"conclusions={stats['docs_conclusions']:,}")
    print(f"  Abbreviations   : {stats['abbrevs_extracted']:,}")
    print(f"  Preseed tokens  : {len(final_preseed):,}")
    print(f"  Output          : {output_dir}")
    print(f"{'='*65}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Biomedical Corpus Preprocessing Pipeline v2"
    )
    p.add_argument("--corpus",       required=True)
    p.add_argument("--output_dir",   required=True)
    p.add_argument("--preseed_raw",  default=None)
    p.add_argument("--keep_list",    default=None)
    p.add_argument("--block_list",   default=None)
    args = p.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        print(f"ERROR: corpus not found: {corpus_path}")
        sys.exit(1)

    run_pipeline(
        corpus_path      = corpus_path,
        output_dir       = args.output_dir,
        preseed_raw_path = args.preseed_raw,
        keep_path        = args.keep_list,
        block_path       = args.block_list,
    )


if __name__ == "__main__":
    main()
