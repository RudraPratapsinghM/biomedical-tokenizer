"""
Biomedical Corpus Preprocessing Pipeline
==========================================
Reads a cleaned corpus (one abstract per line) and produces a
tokenizer-ready corpus with structure tokens injected.

What it does in one pass:
  1. Title / abstract structure tokens  (<|title|>  <|abstract|>)
  2. Translated abstract tagging        (<|translated|>)
  3. Section-type token injection       (<|background|> <|methods|>
                                         <|results|>   <|conclusions|>)
  4. Abbreviation extraction table      (abbreviations.json)
  5. Preseed file construction          (from KEEP/BLOCK lists)

What it does NOT do (deliberately):
  - Numerical normalisation — dropped entirely.
    pH, EC numbers, doses, isotope labels carry precise biomedical meaning.
    BPE learns numeric patterns naturally from frequency.
  - Re-cleaning — assumes input is already cleaned.

Checkpoint system:
  Progress is saved after every 50,000 lines.
  Safe to kill (Ctrl+C) and resume — just re-run the same command.

Special tokens produced:
  <|endoftext|>    document boundary
  <|pad|>          padding
  <|unk|>          unknown
  <|title|>        before title text
  <|abstract|>     before body text
  <|translated|>   foreign-journal / translated abstract
  <|background|>   BACKGROUND section
  <|methods|>      METHODS section
  <|results|>      RESULTS section
  <|conclusions|>  CONCLUSIONS/CONCLUSION section

Usage (Windows):
  python biomedical_preprocess_pipeline.py ^
      --corpus      D:\\TRANSFER\\pubmed_cleaned\\corpus_full_cleaned.txt ^
      --output_dir  D:\\TRANSFER\\tokenizer_ready ^
      --keep_list   D:\\TRANSFER\\KEEP_LIST.txt ^
      --block_list  D:\\TRANSFER\\BLOCK_LIST.txt

  Preseed arg is optional — skip if you are not using n-gram miner output:
      --preseed_raw D:\\TRANSFER\\ngram_analysis\\special_tokens_preseed.txt

Outputs (all in output_dir):
  corpus_preprocessed.txt   tokenizer training corpus
  abbreviations.json        auto-extracted abbreviation table
  special_tokens.txt        10 special tokens for tokenizer config
  preseed_final.txt         warm-start vocabulary (if keep_list provided)
  pipeline_report.txt       full stats on every transformation applied
  pipeline_checkpoint.json  internal — do not delete while running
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

SPECIAL_TOKENS_SET = set(SPECIAL_TOKENS)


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
        r'\b(CONCLUSIONS?|CONCLUSION AND RELEVANCE|SUMMARY|INTERPRETATION'
        r'|SIGNIFICANCE|IMPLICATIONS?)'
        r'[\s]*:[\s]*',
        re.IGNORECASE
    ), "<|conclusions|> "),
]

# Pattern to detect translated / bracket-notation abstracts
# e.g. "[Title in Spanish]" or text where >40% chars are non-ASCII
BRACKET_TITLE_RE = re.compile(r'^\s*\[.{5,}\]')
NON_ASCII_RE     = re.compile(r'[^\x00-\x7F]')

# Abbreviation extraction: matches "ABBR (expansion)" or "(expansion) ABBR"
ABBREV_RE = re.compile(
    r'\b([A-Z]{2,8})\s+\(([^()]{3,60})\)'
    r'|'
    r'\(([^()]{3,60})\)\s+([A-Z]{2,8})\b'
)


# ── Checkpoint ─────────────────────────────────────────────────────────────────

class Checkpoint:
    def __init__(self, path: Path):
        self.path = path
        self.data = {
            "lines_done": 0,
            "docs_total": 0,
            "docs_translated": 0,
            "docs_background": 0,
            "docs_methods": 0,
            "docs_results": 0,
            "docs_conclusions": 0,
            "abbrevs": {},
            "started_at": datetime.now().isoformat(),
            "last_updated": None,
        }
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                self.data.update(saved)
                print(f"[CHECKPOINT] Resuming from line {self.data['lines_done']:,}")
            except Exception as e:
                print(f"[CHECKPOINT] Could not read checkpoint ({e}), starting fresh.")

    def save(self):
        self.data["last_updated"] = datetime.now().isoformat()
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f)
        tmp.replace(self.path)

    def delete(self):
        if self.path.exists():
            self.path.unlink()


# ── List file parser ───────────────────────────────────────────────────────────

# Lines that are section headers / comments, not tokens
_SKIP_LINE_RE = re.compile(
    r'^\s*$'                         # blank
    r'|^#'                           # comment
    r'|^─{3,}'                       # ruler
    r'|^={3,}'                       # ruler
    r'|^\s*[\{\}]\s*$'              # bare brace
    r'|^\s*\d+\s*$'                 # bare number
    r'|^[A-Z][A-Z\s\-]+[\{:]'       # ALL-CAPS HEADER{ or HEADER:
    r'|^(?:Borderline|Important|IMPORTANT|keep\s|bloked\s|block\s)',
    re.IGNORECASE
)


def _parse_list_file(path: Path) -> list[str]:
    """Return a list of token strings from a KEEP_LIST or BLOCK_LIST file."""
    if path is None or not path.exists():
        return []
    tokens = []
    seen = set()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            # Strip inline header prefix like "HEADER{token, token"
            header_m = re.match(r'^[A-Z][A-Z\s\-]+[\{:]\s*', line)
            if header_m:
                line = line[header_m.end():]
            if _SKIP_LINE_RE.match(line):
                continue
            # Lines may be comma-separated
            for part in line.split(","):
                tok = part.strip().strip("{}").strip()
                if tok and tok.lower() not in seen:
                    seen.add(tok.lower())
                    tokens.append(tok)
    return tokens


# ── Core preprocessing ─────────────────────────────────────────────────────────

def is_translated(line: str) -> bool:
    """Return True if this looks like a translated / non-English abstract."""
    if BRACKET_TITLE_RE.match(line):
        return True
    non_ascii = len(NON_ASCII_RE.findall(line))
    if len(line) > 0 and non_ascii / len(line) > 0.25:
        return True
    return False


def inject_section_tokens(text: str) -> tuple[str, dict]:
    """Replace section label prefixes with special tokens. Returns (text, flags)."""
    flags = {k: False for k in ("background", "methods", "results", "conclusions")}
    for pattern, replacement in SECTION_PATTERNS:
        new_text = pattern.sub(replacement, text)
        if new_text != text:
            key = replacement.strip("<|>").strip()
            if key in flags:
                flags[key] = True
            text = new_text
    return text, flags


def extract_abbreviations(text: str) -> list[tuple[str, str]]:
    """Extract (abbreviation, expansion) pairs from a line of text."""
    pairs = []
    for m in ABBREV_RE.finditer(text):
        if m.group(1):   # ABBR (expansion)
            pairs.append((m.group(1), m.group(2).strip()))
        else:            # (expansion) ABBR
            pairs.append((m.group(4), m.group(3).strip()))
    return pairs


def preprocess_line(line: str) -> tuple[str, dict]:
    """
    Apply all preprocessing to a single corpus line.
    Input:  raw abstract line  (may or may not have a title prefix)
    Output: (preprocessed_line, stats_dict)
    """
    line = line.rstrip("\r\n").strip()
    if not line:
        return "", {}

    stats = {
        "translated": False,
        "background": False,
        "methods":    False,
        "results":    False,
        "conclusions": False,
        "abbrevs":    [],
    }

    # Detect translation
    translated = is_translated(line)
    stats["translated"] = translated

    # Extract abbreviations before we touch the text
    stats["abbrevs"] = extract_abbreviations(line)

    # Inject section tokens
    line, sec_flags = inject_section_tokens(line)
    stats.update(sec_flags)

    # Build the final structured line
    # Format: <|title|> {first sentence or title portion} <|abstract|> {rest}
    # If we cannot split, wrap the whole thing as abstract only.
    #
    # Heuristic: first sentence (up to first ". " or 120 chars) is the title
    # For PubMed data the title and abstract are already concatenated in the corpus.
    # We do a simple first-sentence split.

    dot_pos = line.find(". ")
    if 10 < dot_pos < 250:
        title_part    = line[:dot_pos + 1].strip()
        abstract_part = line[dot_pos + 1:].strip()
    else:
        title_part    = ""
        abstract_part = line

    parts = []
    if translated:
        parts.append("<|translated|>")
    if title_part:
        parts.append(f"<|title|> {title_part}")
    parts.append(f"<|abstract|> {abstract_part}")

    return " ".join(parts), stats


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run_pipeline(
    corpus_path:      Path,
    output_dir:       str,
    preseed_raw_path: Path | None,
    keep_path:        Path | None,
    block_path:       Path | None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_corpus  = output_dir / "corpus_preprocessed.txt"
    ckpt_path   = output_dir / "pipeline_checkpoint.json"
    abbrev_path = output_dir / "abbreviations.json"
    special_path= output_dir / "special_tokens.txt"
    preseed_path= output_dir / "preseed_final.txt"
    report_path = output_dir / "pipeline_report.txt"

    ckpt = Checkpoint(ckpt_path)
    lines_done = ckpt.data["lines_done"]

    # ── Count total lines for ETA ──────────────────────────────────────────────
    print("Counting lines in corpus...", end=" ", flush=True)
    total_lines = sum(1 for _ in open(corpus_path, "rb"))
    print(f"{total_lines:,}")

    if lines_done >= total_lines:
        print("[CHECKPOINT] All lines already processed. Nothing to do.")
        _write_outputs(ckpt, output_dir, out_corpus, abbrev_path,
                       special_path, preseed_path, report_path,
                       keep_path, block_path, preseed_raw_path, total_lines, 0)
        return

    # ── Open output file (append if resuming) ─────────────────────────────────
    mode = "a" if lines_done > 0 else "w"
    print(f"\nOpening output corpus in '{mode}' mode: {out_corpus}")
    print(f"Starting from line {lines_done:,} / {total_lines:,}\n")

    abbrev_counter = Counter(
        {k: v for k, v in ckpt.data.get("abbrevs", {}).items()}
    )

    SAVE_EVERY = 50_000
    LOG_EVERY  = 10_000

    t_start = time.time()
    t_last  = t_start

    with open(corpus_path, "r", encoding="utf-8", errors="replace") as fin, \
         open(out_corpus, mode, encoding="utf-8") as fout:

        for i, raw_line in enumerate(fin):
            # Skip already-processed lines
            if i < lines_done:
                continue

            processed, stats = preprocess_line(raw_line)
            if not processed:
                continue

            fout.write(processed + "\n")

            # Update counters
            ckpt.data["docs_total"]      += 1
            if stats.get("translated"):   ckpt.data["docs_translated"]  += 1
            if stats.get("background"):   ckpt.data["docs_background"]  += 1
            if stats.get("methods"):      ckpt.data["docs_methods"]     += 1
            if stats.get("results"):      ckpt.data["docs_results"]     += 1
            if stats.get("conclusions"):  ckpt.data["docs_conclusions"] += 1

            for abbr, expansion in stats.get("abbrevs", []):
                key = f"{abbr}|||{expansion}"
                abbrev_counter[key] += 1

            # Progress + checkpoint
            current_line = i + 1
            if current_line % LOG_EVERY == 0:
                elapsed   = time.time() - t_start
                done_frac = (current_line - lines_done) / max(total_lines - lines_done, 1)
                eta_secs  = (elapsed / max(done_frac, 1e-9)) * (1 - done_frac)
                speed     = (current_line - lines_done) / max(elapsed, 1)
                print(
                    f"  [{current_line:>10,} / {total_lines:,}]"
                    f"  {100*current_line/total_lines:5.1f}%"
                    f"  speed={speed:,.0f} lines/s"
                    f"  ETA={str(timedelta(seconds=int(eta_secs)))}"
                )

            if current_line % SAVE_EVERY == 0:
                ckpt.data["lines_done"] = current_line
                ckpt.data["abbrevs"]    = dict(abbrev_counter.most_common(50_000))
                ckpt.save()
                fout.flush()

    # Final checkpoint save
    ckpt.data["lines_done"] = total_lines
    ckpt.data["abbrevs"]    = dict(abbrev_counter.most_common(50_000))
    ckpt.save()

    elapsed_total = time.time() - t_start
    print(f"\nProcessing complete in {str(timedelta(seconds=int(elapsed_total)))}")

    _write_outputs(ckpt, output_dir, out_corpus, abbrev_path,
                   special_path, preseed_path, report_path,
                   keep_path, block_path, preseed_raw_path,
                   total_lines, elapsed_total)

    ckpt.delete()
    print(f"\nAll done. Outputs in: {output_dir}")


def _write_outputs(
    ckpt, output_dir, out_corpus, abbrev_path,
    special_path, preseed_path, report_path,
    keep_path, block_path, preseed_raw_path,
    total_lines, elapsed
):
    stats = ckpt.data

    # ── Abbreviation table ─────────────────────────────────────────────────────
    abbrev_table = {}
    for key, count in stats.get("abbrevs", {}).items():
        if "|||" in key:
            abbr, expansion = key.split("|||", 1)
            if abbr not in abbrev_table or abbrev_table[abbr]["count"] < count:
                abbrev_table[abbr] = {"expansion": expansion, "count": count}
    abbrev_table = dict(
        sorted(abbrev_table.items(), key=lambda x: -x[1]["count"])
    )
    with open(abbrev_path, "w", encoding="utf-8") as f:
        json.dump(abbrev_table, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {abbrev_path.name}  ({len(abbrev_table):,} abbreviations)")

    # ── Special tokens file ────────────────────────────────────────────────────
    with open(special_path, "w", encoding="utf-8") as f:
        for tok in SPECIAL_TOKENS:
            f.write(tok + "\n")
    print(f"  Saved: {special_path.name}  ({len(SPECIAL_TOKENS)} tokens)")

    # ── Preseed file ───────────────────────────────────────────────────────────
    final_preseed = list(SPECIAL_TOKENS)  # always first
    seen = set(t.lower() for t in final_preseed)

    # Add from KEEP_LIST
    keep_tokens  = _parse_list_file(keep_path)
    block_tokens = set(t.lower() for t in _parse_list_file(block_path))

    keep_added = 0
    for tok in keep_tokens:
        if tok.lower() not in seen and tok.lower() not in block_tokens:
            final_preseed.append(tok)
            seen.add(tok.lower())
            keep_added += 1

    # Add from raw preseed (n-gram miner output), filtered by block list
    miner_added = miner_blocked = 0
    if preseed_raw_path and Path(preseed_raw_path).exists():
        with open(preseed_raw_path, "r", encoding="utf-8") as f:
            for line in f:
                tok = line.strip()
                if not tok or tok.startswith("#"):
                    continue
                if tok in SPECIAL_TOKENS_SET:
                    continue
                if tok.lower() in seen:
                    continue
                if tok.lower() in block_tokens:
                    miner_blocked += 1
                    continue
                final_preseed.append(tok)
                seen.add(tok.lower())
                miner_added += 1

    with open(preseed_path, "w", encoding="utf-8") as f:
        f.write("# Biomedical Preseed Vocabulary\n")
        f.write(f"# Generated : {datetime.now().isoformat()}\n")
        f.write(f"# Special tokens : {len(SPECIAL_TOKENS)}\n")
        f.write(f"# From keep list : {keep_added}\n")
        f.write(f"# From miner     : {miner_added}  (blocked: {miner_blocked})\n")
        f.write(f"# Total          : {len(final_preseed)}\n#\n")
        for tok in final_preseed:
            f.write(tok + "\n")
    print(f"  Saved: {preseed_path.name}  ({len(final_preseed)} tokens)")

    # ── Report ─────────────────────────────────────────────────────────────────
    W = 65
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * W + "\n")
        f.write("  BIOMEDICAL CORPUS PREPROCESSING PIPELINE — REPORT\n")
        f.write("=" * W + "\n\n")
        f.write(f"  Generated : {datetime.now().isoformat()}\n")
        f.write(f"  Runtime   : {str(timedelta(seconds=int(elapsed)))}\n\n")

        def row(label, value):
            f.write(f"  {label:<40} {value:>12}\n")

        f.write("── CORPUS STATS ─────────────────────────────────────────\n")
        row("Total lines in input",    f"{total_lines:,}")
        row("Documents written",       f"{stats['docs_total']:,}")
        f.write("\n")

        f.write("── STRUCTURE TOKENS ─────────────────────────────────────\n")
        row("<|translated|> docs",     f"{stats['docs_translated']:,}")
        pct = lambda k: f"{100*stats[k]/max(stats['docs_total'],1):.1f}%"
        row("  % translated",          pct('docs_translated'))
        row("<|background|> docs",     f"{stats['docs_background']:,}")
        row("  % with background",     pct('docs_background'))
        row("<|methods|> docs",        f"{stats['docs_methods']:,}")
        row("  % with methods",        pct('docs_methods'))
        row("<|results|> docs",        f"{stats['docs_results']:,}")
        row("  % with results",        pct('docs_results'))
        row("<|conclusions|> docs",    f"{stats['docs_conclusions']:,}")
        row("  % with conclusions",    pct('docs_conclusions'))
        f.write("\n")

        f.write("── NUMERICAL NORMALISATION ──────────────────────────────\n")
        f.write("  DISABLED. Numbers left as-is.\n")
        f.write("  Reason: pH, EC numbers, doses, isotope labels carry\n")
        f.write("  precise meaning. BPE learns numeric patterns from freq.\n\n")

        f.write("── ABBREVIATION TABLE ───────────────────────────────────\n")
        row("Unique abbreviations found", f"{len(abbrev_table):,}")
        f.write("\n")

        f.write("── PRESEED ──────────────────────────────────────────────\n")
        row("Special tokens",          f"{len(SPECIAL_TOKENS)}")
        row("From keep list",          f"{keep_added}")
        row("From miner (added)",      f"{miner_added}")
        row("From miner (blocked)",    f"{miner_blocked}")
        row("Total preseed tokens",    f"{len(final_preseed)}")
        f.write("\n")

        f.write("── OUTPUT FILES ─────────────────────────────────────────\n")
        f.write("  corpus_preprocessed.txt   tokenizer training corpus\n")
        f.write("  abbreviations.json        review manually\n")
        f.write("  special_tokens.txt        10 special tokens\n")
        f.write("  preseed_final.txt         warm-start vocabulary\n\n")

        f.write("── TOP 50 ABBREVIATIONS ─────────────────────────────────\n")
        for abbr, data in list(abbrev_table.items())[:50]:
            f.write(f"  {abbr:<12} {data['count']:>8,}  {data['expansion']}\n")

        f.write(f"\n{'='*W}\n")

    print(f"  Saved: {report_path.name}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Biomedical Corpus Preprocessing Pipeline"
    )
    p.add_argument("--corpus",       required=True,
                   help="Path to cleaned corpus (one abstract per line)")
    p.add_argument("--output_dir",   required=True,
                   help="Directory for all outputs")
    p.add_argument("--preseed_raw",  default=None,
                   help="Raw preseed from n-gram miner (optional)")
    p.add_argument("--keep_list",    default=None,
                   help="Path to KEEP_LIST.txt")
    p.add_argument("--block_list",   default=None,
                   help="Path to BLOCK_LIST.txt")
    args = p.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        print(f"ERROR: corpus not found: {corpus_path}")
        sys.exit(1)

    run_pipeline(
        corpus_path      = corpus_path,
        output_dir       = args.output_dir,
        preseed_raw_path = Path(args.preseed_raw) if args.preseed_raw else None,
        keep_path        = Path(args.keep_list)   if args.keep_list   else None,
        block_path       = Path(args.block_list)  if args.block_list  else None,
    )


if __name__ == "__main__":
    main()
