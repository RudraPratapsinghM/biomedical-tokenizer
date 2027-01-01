"""
Moses Preprocessing Pipeline v3 -- PARALLEL, chunk-based, crash-safe
======================================================================
Stage 3: takes Stage 2's output (corpus_preprocessed.txt, structure tokens
already inserted) and applies real Moses tokenization.

TOKENIZATION SETTINGS (verified, not assumed):
Real sacremoses, with structure tokens (<|title|>, <|abstract|>, ...) pulled
aside before Moses sees them and put back after. NOTHING ELSE.
No protected patterns. This was checked directly: on the first 5,000 lines,
this exact setting reproduces the validated dev corpus (corpus_moses_vanilla.txt)
with 0 differing lines. An earlier version added "shape-based" protected
patterns for charges (Ca2+) and isotopes (137Cs); those were WRONG -- the
charge pattern also matched the "3-" in names like 2,3-diphosphoglycerate and
turned them into "2 , 3-diphosphoglycerate", and the corpus no longer matched
the one all validation was done on. Consequence of the correct setting:
charges come out split ("Mg2 +"), same as the dev corpus. The term-mining
stage already reconstructs split charges (cd4+ etc.), so this is expected.

DESIGN (stability first):
Work is split into fixed-size line CHUNKS (default 500,000 lines). Each chunk
is processed independently by one worker, streamed line by line (constant
memory per worker), into its OWN output file. A chunk counts as "done" only
after a .done marker is written, which happens only after its output is
flushed and fsynced. A crash costs at most the chunks that were in flight.
Re-running the exact same command skips every finished chunk. Before merging,
every chunk's line count is checked against the index.

Usage:
  python moses_preprocess_v3_parallel.py --input <corpus_preprocessed.txt> --output <corpus_moses.txt>
      [--workers N] [--chunk_size 500000]
  pip install sacremoses
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
from datetime import datetime, timedelta
from itertools import islice
from pathlib import Path

STRUCTURE_TOKENS = [
    "<|endoftext|>", "<|title|>", "<|abstract|>", "<|background|>",
    "<|methods|>", "<|results|>", "<|conclusions|>", "<|translated|>",
]
_STRUCT_PATTERN = re.compile("(" + "|".join(re.escape(t) for t in STRUCTURE_TOKENS) + ")")

# Deliberately empty. See the note at the top of this file.
PROTECTED_PATTERNS = []


def moses_line(mt, line):
    parts = _STRUCT_PATTERN.split(line.rstrip("\n"))
    out = []
    for part in parts:
        if part in STRUCTURE_TOKENS:
            out.append(part)
        elif part.strip():
            out.append(mt.tokenize(part, protected_patterns=PROTECTED_PATTERNS,
                                    escape=False, return_str=True))
    return " ".join(out)


# ── Stage A: build a byte-offset chunk index (once; reused on every resume) ──

def build_chunk_index(input_path, chunk_size, index_path):
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("chunk_size") != chunk_size:
            print(f"ERROR: existing index at {index_path} was built with "
                  f"chunk_size={existing.get('chunk_size')}, but you requested "
                  f"chunk_size={chunk_size}.")
            print("Refusing to silently reuse a mismatched index. Either delete the chunk")
            print("output directory to rebuild fresh, or omit --chunk_size.")
            sys.exit(1)
        print(f"Reusing existing chunk index: {index_path}")
        return existing

    print("Building chunk index (one-time scan -- counts lines + records byte offsets)...")
    chunks = []
    t0 = time.time()
    with open(input_path, "rb") as f:
        chunk_start_byte = 0
        chunk_start_line = 0
        line_count_in_chunk = 0
        line_no = 0
        while True:
            line = f.readline()
            if not line:
                break
            line_no += 1
            line_count_in_chunk += 1
            if line_count_in_chunk == chunk_size:
                chunks.append({
                    "chunk_id": len(chunks),
                    "start_line": chunk_start_line,
                    "end_line": line_no,
                    "start_byte": chunk_start_byte,
                    "end_byte": f.tell(),
                })
                chunk_start_byte = f.tell()
                chunk_start_line = line_no
                line_count_in_chunk = 0
        if line_count_in_chunk > 0:
            chunks.append({
                "chunk_id": len(chunks),
                "start_line": chunk_start_line,
                "end_line": line_no,
                "start_byte": chunk_start_byte,
                "end_byte": f.tell(),
            })
    total_lines = line_no
    print(f"Index built in {time.time()-t0:.1f}s -- {total_lines:,} lines, {len(chunks)} chunks\n")

    index = {"total_lines": total_lines, "chunk_size": chunk_size, "chunks": chunks}
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    return index


# ── Stage B: worker -- process ONE chunk, atomically, streaming ──

def process_chunk(args):
    chunk, input_path, chunk_dir = args
    out_path = chunk_dir / f"chunk_{chunk['chunk_id']:06d}.txt"
    done_path = chunk_dir / f"chunk_{chunk['chunk_id']:06d}.done"

    if done_path.exists():
        return chunk["chunk_id"], "skipped (already done)"

    from sacremoses import MosesTokenizer  # fresh instance per worker process
    mt = MosesTokenizer(lang="en")

    t0 = time.time()
    expected = chunk["end_line"] - chunk["start_line"]
    n_lines = 0
    # Stream the chunk one line at a time -- never hold a whole chunk in RAM.
    with open(input_path, "rb") as fin, open(out_path, "w", encoding="utf-8") as fout:
        fin.seek(chunk["start_byte"])
        for raw_line in islice(fin, expected):
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            fout.write(moses_line(mt, line) + "\n")
            n_lines += 1
        fout.flush()
        os.fsync(fout.fileno())  # force to disk before this chunk can be marked done

    with open(done_path, "w", encoding="utf-8") as f:
        json.dump({"lines_written": n_lines, "expected": expected,
                    "elapsed": time.time() - t0}, f)

    status = "done" if n_lines == expected else f"done but MISMATCH ({n_lines} vs {expected})"
    return chunk["chunk_id"], status


# ── Stage C: merge all verified chunks into the final output, in order ──

def merge_chunks(chunks, chunk_dir, output_path):
    print("Merging verified chunks into final output...")
    with open(output_path, "w", encoding="utf-8") as fout:
        for chunk in sorted(chunks, key=lambda c: c["chunk_id"]):
            part_path = chunk_dir / f"chunk_{chunk['chunk_id']:06d}.txt"
            with open(part_path, "r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
    print(f"Merged into {output_path}")


def run(input_path, output_path, chunk_size, num_workers):
    input_path = Path(input_path)
    output_path = Path(output_path)
    chunk_dir = output_path.with_name(output_path.stem + "_chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    index_path = chunk_dir / "chunk_index.json"
    report_path = output_path.with_name(output_path.stem + "_report.txt")

    if not input_path.exists():
        print(f"ERROR: input not found: {input_path}")
        sys.exit(1)

    index = build_chunk_index(input_path, chunk_size, index_path)
    chunks = index["chunks"]
    total_lines = index["total_lines"]

    done_ids = {c["chunk_id"] for c in chunks
                if (chunk_dir / f"chunk_{c['chunk_id']:06d}.done").exists()}
    todo = [c for c in chunks if c["chunk_id"] not in done_ids]
    print(f"{len(chunks)} total chunks | {len(done_ids)} already done | {len(todo)} to process")
    print(f"Using {num_workers} worker processes\n")

    t0 = time.time()
    completed = len(done_ids)
    if todo:
        with mp.Pool(processes=num_workers) as pool:
            work_args = [(c, input_path, chunk_dir) for c in todo]
            for chunk_id, status in pool.imap_unordered(process_chunk, work_args):
                completed += 1
                elapsed = time.time() - t0
                rate = (completed - len(done_ids)) / elapsed if elapsed > 0 else 0
                eta = str(timedelta(seconds=int((len(chunks) - completed) / rate))) if rate > 0 else "?"
                print(f"  chunk {chunk_id:>5} {status:<28} | {completed}/{len(chunks)} chunks | ETA {eta}")

    elapsed_processing = time.time() - t0
    print(f"\nProcessing pass done in {str(timedelta(seconds=int(elapsed_processing)))}")

    # ── Verify every chunk before merging -- clear bad markers so a re-run fixes them ──
    all_ok = True
    for c in chunks:
        done_path = chunk_dir / f"chunk_{c['chunk_id']:06d}.done"
        if not done_path.exists():
            print(f"MISSING chunk {c['chunk_id']} -- rerun this script to finish it")
            all_ok = False
            continue
        with open(done_path, encoding="utf-8") as f:
            meta = json.load(f)
        expected = c["end_line"] - c["start_line"]
        if meta["lines_written"] != expected:
            print(f"MISMATCH chunk {c['chunk_id']}: wrote {meta['lines_written']}, "
                  f"expected {expected} -- clearing marker, rerun to fix")
            done_path.unlink()
            all_ok = False

    if not all_ok:
        print("\nNot all chunks verified. Re-run this exact command to retry only the "
              "missing/bad chunks -- everything else stays done and gets skipped.")
        return

    merge_chunks(chunks, chunk_dir, output_path)

    # ── Final verification on the merged output ──
    print("\n" + "=" * 60)
    print("FINAL VERIFICATION")
    print("=" * 60)
    n_lines_out = sum(1 for _ in open(output_path, encoding="utf-8"))
    parity_ok = n_lines_out == total_lines
    print(f"Line count parity: input={total_lines:,} output={n_lines_out:,} "
          f"{'OK' if parity_ok else 'MISMATCH -- INVESTIGATE'}")

    struct_before = {t: 0 for t in STRUCTURE_TOKENS}
    struct_after = {t: 0 for t in STRUCTURE_TOKENS}
    n_chars_in, n_chars_out = 0, 0
    with open(input_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            n_chars_in += len(line)
            for t in STRUCTURE_TOKENS:
                struct_before[t] += line.count(t)
    with open(output_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            n_chars_out += len(line)
            for t in STRUCTURE_TOKENS:
                struct_after[t] += line.count(t)

    growth = (n_chars_out - n_chars_in) / n_chars_in * 100 if n_chars_in else 0
    print(f"Character growth: {growth:+.2f}% "
          f"({'OK -- Moses ran' if growth > 0.5 else 'SUSPICIOUS -- Moses may not have run'})")
    struct_ok = struct_before == struct_after
    print(f"Structure tokens preserved exactly: {'OK' if struct_ok else 'MISMATCH -- INVESTIGATE'}")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("MOSES PREPROCESSING v3 (PARALLEL, CHUNK-BASED) REPORT\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"Input:  {input_path}\nOutput: {output_path}\n\n")
        f.write(f"Total lines:      {total_lines:,}\n")
        f.write(f"Chunks:           {len(chunks)} x {chunk_size:,} lines\n")
        f.write(f"Workers used:     {num_workers}\n")
        f.write(f"Processing time:  {str(timedelta(seconds=int(elapsed_processing)))}\n")
        f.write(f"Line parity:      {'OK' if parity_ok else 'MISMATCH'}\n")
        f.write(f"Character growth: {growth:+.2f}%\n")
        f.write(f"Structure tokens: {'preserved' if struct_ok else 'MISMATCH'}\n")
        f.write("\nProtected patterns: none (structure-token protection only;\n")
        f.write("matches the validated dev corpus on the first 5,000 lines)\n")

    print(f"\nDONE. Report: {report_path}")
    print("NEXT: run check_moses_corpus.bat -- its CHECK 3 should show 0 differing lines.")
    print("(Its CHECK 1 will now say charges are split / 'unexpected' -- that is the")
    print(" correct behavior for this corpus, ignore that message.)")
    print(f"\nChunk working files are in {chunk_dir} -- safe to delete once verified.")


def main():
    p = argparse.ArgumentParser(description="Moses preprocessing v3 -- parallel, chunk-based, crash-safe")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--chunk_size", type=int, default=500_000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()
    run(args.input, args.output, args.chunk_size, args.workers)


if __name__ == "__main__":
    main()
