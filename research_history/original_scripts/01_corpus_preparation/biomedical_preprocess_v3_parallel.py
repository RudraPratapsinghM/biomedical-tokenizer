"""
Biomedical Preprocessing Pipeline v3 -- PARALLEL, chunk-based, crash-safe
===========================================================================
Same VALIDATED transform logic as the original biomedical_preprocess_pipeline.py
(title/abstract splitting, section token injection, abbreviation extraction)
-- reused VERBATIM, unchanged -- wrapped in the same chunk-based parallel +
crash-safe architecture already proven on Stage 3 (moses_preprocess_v3_parallel.py).

WHY THIS EXISTS:
The original script's docstring claimed "checkpoint every 50,000 lines...
safe to kill and resume" but the actual code never implemented this -- just
a progress print, no real checkpoint. At the ~13.8 hour projected runtime on
the full 38GB corpus (single-threaded), a crash would lose everything.

TWO THINGS THAT ARE GENUINELY DIFFERENT FROM STAGE 3 (read before trusting this):

1. BLANK LINES ARE INTENTIONALLY SKIPPED, NOT 1:1.
   The original logic does `if not text: continue` -- a blank input line
   produces ZERO output lines. This means output line count can legitimately
   be LESS than input line count. The correct invariant here is
   "output lines == docs_total" (count of non-blank documents actually
   processed), NOT "output lines == input lines" like Stage 3 used.
   Using Stage 3's check here would falsely flag every chunk containing a
   blank line as broken.

2. ABBREVIATION COUNTING IS GLOBAL, NOT PER-CHUNK.
   Only abbreviations appearing 3+ times ANYWHERE in the corpus get kept
   (with their most common expansion). Each chunk computes its own LOCAL
   abbreviation counts; a final aggregation step sums every chunk's counts
   together before applying the same filter the original script used --
   mathematically identical to one giant single-pass count, just computed
   in parallel pieces and merged.

Usage:
  python biomedical_preprocess_v3_parallel.py \
      --corpus D:\\TRANSFER\\pubmed_cleaned\\corpus_full_cleaned.txt \
      --output_dir D:\\TRANSFER\\P2\\... \
      [--keep_list ...] [--block_list ...] \
      [--chunk_size 500000] [--workers N]
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter
from itertools import islice
from datetime import datetime, timedelta
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════
# EVERYTHING IN THIS SECTION IS REUSED VERBATIM FROM THE VALIDATED ORIGINAL
# ══════════════════════════════════════════════════════════════════════════

SPECIAL_TOKENS = [
    "<|endoftext|>", "<|pad|>", "<|unk|>", "<|title|>", "<|abstract|>",
    "<|translated|>", "<|background|>", "<|methods|>", "<|results|>", "<|conclusions|>",
]

SECTION_PATTERNS = [
    (re.compile(r'\b(BACKGROUND|INTRODUCTION|AIM|OBJECTIVE|OBJECTIVES|PURPOSE|CONTEXT)[\s]*:[\s]*', re.IGNORECASE), "<|background|> "),
    (re.compile(r'\b(METHODS?|METHODOLOGY|MATERIALS?\s+AND\s+METHODS?|PATIENTS?\s+AND\s+METHODS?|STUDY\s+DESIGN|DESIGN|PROCEDURE)[\s]*:[\s]*', re.IGNORECASE), "<|methods|> "),
    (re.compile(r'\b(RESULTS?|FINDINGS?|OUTCOMES?|OBSERVATIONS?)[\s]*:[\s]*', re.IGNORECASE), "<|results|> "),
    (re.compile(r'\b(CONCLUSIONS?|SUMMARY|INTERPRETATION|IMPLICATIONS?|SIGNIFICANCE)[\s]*:[\s]*', re.IGNORECASE), "<|conclusions|> "),
]

ABBREV_PATTERN = re.compile(r"([A-Za-z][a-zA-Z\s\-']{3,60}?)\s*\(([A-Z][A-Z0-9\-]{1,7})\)")
_EXPANSION_STRIP = re.compile(r"^(the|a|an|of|with|for|and|or|in|s|s'|'s)\s+", re.IGNORECASE)
ABBREV_BLOCKLIST = {
    "I", "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI",
    "A", "B", "C", "D", "E", "F", "G", "H",
    "VS", "IE", "EG", "ET", "AL", "SEE", "FIG", "NB",
    "USA", "UK", "US", "EU", "UN",
    "CI", "SD", "SE", "OR", "RR", "HR", "AUC",
}


def clean_expansion(raw):
    text = raw.strip().strip("'\".,;:-")
    text = _EXPANSION_STRIP.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def extract_abbreviations(text, abbrev_counter):
    for match in ABBREV_PATTERN.finditer(text):
        raw_expansion = match.group(1)
        abbrev = match.group(2).strip()
        if abbrev in ABBREV_BLOCKLIST or len(abbrev) < 2:
            continue
        expansion = clean_expansion(raw_expansion)
        words = expansion.split()
        if len(words) < 2 or len(words) > 8:
            continue
        alpha_words = [w for w in words if w.isalpha()]
        if len(alpha_words) < 1:
            continue
        abbrev_counter[(abbrev, expansion)] += 1


def split_title_abstract(text):
    text = text.strip()
    is_translated = False
    bracketed = re.match(r'^(\[.+?\]\.?\s*)(.*)', text, re.DOTALL)
    if bracketed:
        return bracketed.group(1).strip(), bracketed.group(2).strip(), True
    match = re.search(r'(?<=.{30})\.\s+(?=[A-Z])', text)
    if match and match.start() < 200:
        return text[:match.start() + 1].strip(), text[match.end():].strip(), is_translated
    return "", text, is_translated


def inject_section_tokens(text):
    for pattern, replacement in SECTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


_MULTI_SPACE = re.compile(r' {2,}')


def clean_whitespace(text):
    return _MULTI_SPACE.sub(' ', text).strip()


def load_list_file(path):
    tokens = set()
    if not path or not Path(path).exists():
        return tokens
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    content = re.sub(r'^[A-Za-z][^\n]*:\s*\{', '', content, flags=re.MULTILINE)
    content = re.sub(r'^\s*\{', '', content, flags=re.MULTILINE)
    content = content.replace('}', '')
    content = re.sub(r'^(?:Borderline|IMPOTAINT|IMPORTANT|keep |bloked |block|BLOKED|KEEP|BLOCK)[^\n]*$',
                      '', content, flags=re.MULTILINE | re.IGNORECASE)
    content = re.sub(r'^[─=\s]{3,}.*$', '', content, flags=re.MULTILINE)
    content = re.sub(r'^\s*\d+\s*$', '', content, flags=re.MULTILINE)
    for line in content.splitlines():
        parts = re.split(r'\s{2,}', line)
        for part in parts:
            part = part.strip().strip("'\"")
            if part and len(part) >= 2 and not part.isdigit():
                tokens.add(part)
    return tokens


def build_preseed(preseed_raw_path, keep_path, block_path, output_path):
    keep_tokens = load_list_file(keep_path)
    block_tokens = load_list_file(block_path)
    block_lower = {t.lower() for t in block_tokens}
    seen, final = set(), []

    def add(tok):
        key = tok.lower().strip()
        if key and key not in seen:
            seen.add(key)
            final.append(tok)

    for tok in SPECIAL_TOKENS:
        add(tok)
    for tok in sorted(keep_tokens):
        if tok.lower() not in block_lower:
            add(tok)
    if preseed_raw_path and Path(preseed_raw_path).exists():
        with open(preseed_raw_path, "r", encoding="utf-8") as f:
            for line in f:
                tok = line.strip()
                if tok and not tok.startswith("#") and tok.lower() not in block_lower:
                    add(tok)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Biomedical Tokenizer Pre-seed Vocabulary  v3 (parallel)\n")
        f.write(f"# Generated : {datetime.now().isoformat()}\n")
        f.write(f"# Tokens    : {len(final)}\n#\n")
        for tok in final:
            f.write(tok + "\n")
    return final


# ══════════════════════════════════════════════════════════════════════════
# NEW: chunk-based parallel + crash-safe architecture
# ══════════════════════════════════════════════════════════════════════════

def build_chunk_index(input_path, chunk_size, index_path):
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("chunk_size") != chunk_size:
            print(f"ERROR: existing index was built with chunk_size={existing.get('chunk_size')}, "
                  f"you requested {chunk_size}. Delete the chunk directory to rebuild, or omit --chunk_size.")
            sys.exit(1)
        print(f"Reusing existing chunk index: {index_path}")
        return existing

    print("Building chunk index (one-time scan)...")
    chunks = []
    t0 = time.time()
    with open(input_path, "rb") as f:
        chunk_start_byte, chunk_start_line, n_in_chunk, line_no = 0, 0, 0, 0
        while True:
            line = f.readline()
            if not line:
                break
            line_no += 1
            n_in_chunk += 1
            if n_in_chunk == chunk_size:
                chunks.append({"chunk_id": len(chunks), "start_line": chunk_start_line,
                               "end_line": line_no, "start_byte": chunk_start_byte, "end_byte": f.tell()})
                chunk_start_byte, chunk_start_line, n_in_chunk = f.tell(), line_no, 0
        if n_in_chunk > 0:
            chunks.append({"chunk_id": len(chunks), "start_line": chunk_start_line,
                           "end_line": line_no, "start_byte": chunk_start_byte, "end_byte": f.tell()})
    total_lines = line_no
    print(f"Index built in {time.time()-t0:.1f}s -- {total_lines:,} lines, {len(chunks)} chunks\n")
    index = {"total_lines": total_lines, "chunk_size": chunk_size, "chunks": chunks}
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    return index


def process_chunk(args):
    chunk, input_path, chunk_dir = args
    out_path = chunk_dir / f"chunk_{chunk['chunk_id']:06d}.txt"
    meta_path = chunk_dir / f"chunk_{chunk['chunk_id']:06d}.meta.json"
    done_path = chunk_dir / f"chunk_{chunk['chunk_id']:06d}.done"

    if done_path.exists():
        return chunk["chunk_id"], "skipped (already done)"

    local_abbrev = Counter()
    stats = {"docs_total": 0, "docs_translated": 0, "docs_with_title": 0, "docs_with_body": 0,
              "docs_background": 0, "docs_methods": 0, "docs_results": 0, "docs_conclusions": 0}

    n_expected = chunk["end_line"] - chunk["start_line"]
    lines_written = 0
    # Stream the chunk one line at a time -- never hold a whole chunk in RAM.
    with open(input_path, "rb") as fin, open(out_path, "w", encoding="utf-8") as fout:
        fin.seek(chunk["start_byte"])
        for raw_line in islice(fin, n_expected):
            text = raw_line.decode("utf-8", errors="replace").strip()
            if not text:
                continue  # SAME as original -- blank lines produce no output line
            stats["docs_total"] += 1

            extract_abbreviations(text, local_abbrev)
            title_part, body_part, is_translated = split_title_abstract(text)

            if body_part:
                body_part = inject_section_tokens(body_part)
                if "<|background|>" in body_part: stats["docs_background"] += 1
                if "<|methods|>" in body_part: stats["docs_methods"] += 1
                if "<|results|>" in body_part: stats["docs_results"] += 1
                if "<|conclusions|>" in body_part: stats["docs_conclusions"] += 1

            if title_part: title_part = clean_whitespace(title_part)
            if body_part: body_part = clean_whitespace(body_part)

            parts = []
            if is_translated:
                parts.append("<|translated|>")
                stats["docs_translated"] += 1
            if title_part:
                parts.append("<|title|>"); parts.append(title_part)
                stats["docs_with_title"] += 1
            if body_part:
                parts.append("<|abstract|>"); parts.append(body_part)
                stats["docs_with_body"] += 1
            elif not title_part:
                parts.append("<|abstract|>"); parts.append(clean_whitespace(text))

            fout.write(" ".join(parts) + "\n")
            lines_written += 1
        fout.flush()
        os.fsync(fout.fileno())

    # Save local stats + local abbreviation counts (JSON-friendly: list of triples)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "stats": stats,
            "abbrev_counts": [[a, e, c] for (a, e), c in local_abbrev.items()],
        }, f)

    with open(done_path, "w", encoding="utf-8") as f:
        json.dump({"lines_written": lines_written, "docs_total": stats["docs_total"]}, f)

    status = "done" if lines_written == stats["docs_total"] else "done but INTERNAL MISMATCH"
    return chunk["chunk_id"], status


def merge_chunks(chunks, chunk_dir, output_path):
    print("Merging verified chunks into final corpus_preprocessed.txt...")
    with open(output_path, "w", encoding="utf-8") as fout:
        for chunk in sorted(chunks, key=lambda c: c["chunk_id"]):
            part_path = chunk_dir / f"chunk_{chunk['chunk_id']:06d}.txt"
            with open(part_path, "r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
    print(f"Merged into {output_path}")


def aggregate_and_finalize(chunks, chunk_dir, output_dir, preseed_raw_path, keep_path, block_path):
    global_stats = {"docs_total": 0, "docs_translated": 0, "docs_with_title": 0, "docs_with_body": 0,
                     "docs_background": 0, "docs_methods": 0, "docs_results": 0, "docs_conclusions": 0}
    global_abbrev = Counter()

    for c in sorted(chunks, key=lambda c: c["chunk_id"]):
        meta_path = chunk_dir / f"chunk_{c['chunk_id']:06d}.meta.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        for k, v in meta["stats"].items():
            global_stats[k] += v
        for a, e, cnt in meta["abbrev_counts"]:
            global_abbrev[(a, e)] += cnt

    # Same filtering logic as the original script: 3+ occurrences, most common expansion wins
    abbrev_by_abbr = {}
    for (abbrev, expansion), count in global_abbrev.items():
        if count < 3:
            continue
        if abbrev not in abbrev_by_abbr or abbrev_by_abbr[abbrev][1] < count:
            abbrev_by_abbr[abbrev] = (expansion, count)
    abbrev_table = {
        abbr: {"expansion": exp, "count": cnt}
        for abbr, (exp, cnt) in sorted(abbrev_by_abbr.items(), key=lambda x: x[1][1], reverse=True)
    }

    with open(output_dir / "abbreviations.json", "w", encoding="utf-8") as f:
        json.dump(abbrev_table, f, indent=2, ensure_ascii=False)

    with open(output_dir / "special_tokens.txt", "w", encoding="utf-8") as f:
        f.write("# Special tokens for biomedical BPE tokenizer  v3 (parallel)\n")
        f.write(f"# Generated: {datetime.now().isoformat()}\n#\n")
        for tok in SPECIAL_TOKENS:
            f.write(tok + "\n")

    final_preseed = build_preseed(preseed_raw_path, keep_path, block_path, output_dir / "preseed_final.txt")

    return global_stats, abbrev_table, final_preseed


def run(corpus_path, output_dir, preseed_raw_path, keep_path, block_path, chunk_size, num_workers):
    corpus_path = Path(corpus_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir = output_dir / "_stage2_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    index_path = chunk_dir / "chunk_index.json"
    output_path = output_dir / "corpus_preprocessed.txt"
    report_path = output_dir / "pipeline_report.txt"

    if not corpus_path.exists():
        print(f"ERROR: corpus not found: {corpus_path}")
        sys.exit(1)

    index = build_chunk_index(corpus_path, chunk_size, index_path)
    chunks = index["chunks"]

    done_ids = {c["chunk_id"] for c in chunks if (chunk_dir / f"chunk_{c['chunk_id']:06d}.done").exists()}
    todo = [c for c in chunks if c["chunk_id"] not in done_ids]
    print(f"{len(chunks)} total chunks | {len(done_ids)} already done | {len(todo)} to process")
    print(f"Using {num_workers} worker processes\n")

    t0 = time.time()
    completed = len(done_ids)
    if todo:
        with mp.Pool(processes=num_workers) as pool:
            work_args = [(c, corpus_path, chunk_dir) for c in todo]
            for chunk_id, status in pool.imap_unordered(process_chunk, work_args):
                completed += 1
                elapsed = time.time() - t0
                rate = (completed - len(done_ids)) / elapsed if elapsed > 0 else 0
                eta = str(timedelta(seconds=int((len(chunks) - completed) / rate))) if rate > 0 else "?"
                print(f"  chunk {chunk_id:>5} {status:<28} | {completed}/{len(chunks)} chunks | ETA {eta}")

    elapsed_processing = time.time() - t0
    print(f"\nProcessing pass done in {str(timedelta(seconds=int(elapsed_processing)))}")

    # Verify every chunk -- using docs_total (NOT raw line count) since blank lines are dropped
    all_ok = True
    for c in chunks:
        done_path = chunk_dir / f"chunk_{c['chunk_id']:06d}.done"
        if not done_path.exists():
            print(f"MISSING chunk {c['chunk_id']} -- rerun this script to finish it")
            all_ok = False
            continue
        with open(done_path, encoding="utf-8") as f:
            meta = json.load(f)
        if meta["lines_written"] != meta["docs_total"]:
            print(f"MISMATCH chunk {c['chunk_id']}: wrote {meta['lines_written']}, "
                  f"docs_total {meta['docs_total']} -- clearing marker, rerun to fix")
            done_path.unlink()
            all_ok = False

    if not all_ok:
        print("\nNot all chunks verified. Re-run this exact command to retry only the missing/bad chunks.")
        return

    merge_chunks(chunks, chunk_dir, output_path)
    global_stats, abbrev_table, final_preseed = aggregate_and_finalize(
        chunks, chunk_dir, output_dir, preseed_raw_path, keep_path, block_path)

    # ── Final verification: output lines == docs_total (NOT raw input line count) ──
    print("\n" + "=" * 60)
    print("FINAL VERIFICATION")
    print("=" * 60)
    n_lines_out = sum(1 for _ in open(output_path, encoding="utf-8"))
    docs_ok = n_lines_out == global_stats["docs_total"]
    n_blank_skipped = index["total_lines"] - global_stats["docs_total"]
    print(f"Output lines: {n_lines_out:,} | docs_total (non-blank docs processed): "
          f"{global_stats['docs_total']:,} | {'OK' if docs_ok else 'MISMATCH -- INVESTIGATE'}")
    print(f"Blank lines skipped: {n_blank_skipped:,} out of {index['total_lines']:,} total input lines "
          f"({n_blank_skipped/index['total_lines']*100:.2f}%) -- sanity check this looks reasonable, "
          f"not suspiciously large")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("PREPROCESSING PIPELINE REPORT  v3 (PARALLEL, CHUNK-BASED)\n")
        f.write(f"{datetime.now().isoformat()}\n\n")
        f.write(f"Source corpus:      {corpus_path.name}\n")
        f.write(f"Total input lines:  {index['total_lines']:,}\n")
        f.write(f"Blank lines skipped:{n_blank_skipped:,}\n")
        f.write(f"Total documents:    {global_stats['docs_total']:,}\n")
        f.write(f"Chunks:             {len(chunks)} x {chunk_size:,} lines, {num_workers} workers\n")
        f.write(f"Processing time:    {str(timedelta(seconds=int(elapsed_processing)))}\n\n")
        f.write(f"Docs with <|title|>:       {global_stats['docs_with_title']:,}\n")
        f.write(f"Docs with <|abstract|>:    {global_stats['docs_with_body']:,}\n")
        f.write(f"Docs with <|translated|>:  {global_stats['docs_translated']:,}\n")
        f.write(f"Docs with <|background|>:  {global_stats['docs_background']:,}\n")
        f.write(f"Docs with <|methods|>:     {global_stats['docs_methods']:,}\n")
        f.write(f"Docs with <|results|>:     {global_stats['docs_results']:,}\n")
        f.write(f"Docs with <|conclusions|>: {global_stats['docs_conclusions']:,}\n\n")
        f.write(f"Unique abbreviations extracted: {len(abbrev_table):,}\n")
        f.write(f"Preseed tokens: {len(final_preseed):,}\n")

    print(f"\nDONE. Report: {report_path}")
    print(f"Chunk working files are in {chunk_dir} -- safe to delete once you've confirmed the merged output.")


def main():
    p = argparse.ArgumentParser(description="Biomedical preprocessing v3 -- parallel, chunk-based, crash-safe")
    p.add_argument("--corpus", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--preseed_raw", default=None)
    p.add_argument("--keep_list", default=None)
    p.add_argument("--block_list", default=None)
    p.add_argument("--chunk_size", type=int, default=500_000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()
    run(args.corpus, args.output_dir, args.preseed_raw, args.keep_list, args.block_list,
        args.chunk_size, args.workers)


if __name__ == "__main__":
    main()
