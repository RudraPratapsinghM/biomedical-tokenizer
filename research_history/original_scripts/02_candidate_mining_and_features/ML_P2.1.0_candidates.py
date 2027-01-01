"""
ML / P2.1.0 -- Candidate generation + frequency/dispersion counts

Logic is UNCHANGED from the verified notebook
(p2_layer0_get_or_build_tsv_v4.ipynb) -- only CORPUS_PATH and CACHE_DIR
are repointed, from the old era-biased corpus to the new, properly
time-mixed sample.

Three candidate shapes: glued (1-4 word n-grams), reconstructed_hyphen
(word-word), reconstructed_charge (word+). Junk filter rejects
pure-punctuation/digit windows, single-character unigrams, all-stopword
windows, and windows with pure punctuation at either edge.

Usage:
    python ML_P2.1.0_candidates.py
"""

import re
import json
import time
from pathlib import Path
from collections import Counter

# ---------------- Config (REPOINTED) ----------------
CORPUS_PATH = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_train_sample_mixed.txt")
CACHE_DIR = Path(r"D:\TRANSFER\P2\ML\pipeline")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MAX_NGRAM = 4
PROGRESS_EVERY = 500_000
PRUNE_EVERY = 200_000
MAX_LINES = None  # None = full file

STRUCTURE_TOKENS = {
    "<|title|>", "<|abstract|>", "<|translated|>",
    "<|background|>", "<|methods|>", "<|results|>", "<|conclusions|>",
}

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "but",
    "is", "are", "was", "were", "be", "been", "being", "by", "with", "as",
    "that", "this", "these", "those", "it", "its", "from", "which", "not",
    "no", "so", "if", "than", "then", "also", "can", "may", "could", "would",
    "will", "shall", "has", "have", "had", "do", "does", "did", "we", "our",
}

PUNCT_OR_DIGIT_RE = re.compile(r"^[\W\d_]+$")
PURE_PUNCT_RE = re.compile(r"^[^\w\s]+$")
WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
CHARGE_WORD_RE = re.compile(r"^[A-Za-z]{1,4}\d{0,3}$")


def is_junk(candidate_words: list) -> bool:
    joined = "".join(candidate_words)
    if PUNCT_OR_DIGIT_RE.match(joined):
        return True
    if len(candidate_words) == 1 and len(candidate_words[0]) <= 1:
        return True
    if all(w.lower() in STOPWORDS for w in candidate_words):
        return True
    if len(candidate_words) > 1:
        if PURE_PUNCT_RE.match(candidate_words[0]) or PURE_PUNCT_RE.match(candidate_words[-1]):
            return True
    return False


def extract_candidates(tokens: list):
    clean = [t for t in tokens if t not in STRUCTURE_TOKENS]
    n = len(clean)
    candidates = []

    for size in range(1, MAX_NGRAM + 1):
        for i in range(0, n - size + 1):
            window = clean[i:i + size]
            if is_junk(window):
                continue
            cand = " ".join(w.lower() for w in window)
            candidates.append((cand, "glued"))

    for i in range(0, n - 2):
        if clean[i + 1] == "-" and WORD_RE.match(clean[i]) and WORD_RE.match(clean[i + 2]):
            cand = f"{clean[i].lower()}-{clean[i + 2].lower()}"
            candidates.append((cand, "reconstructed_hyphen"))

    for i in range(0, n - 1):
        if clean[i + 1] == "+" and CHARGE_WORD_RE.match(clean[i]):
            cand = f"{clean[i].lower()}+"
            candidates.append((cand, "reconstructed_charge"))

    return candidates


def get_corpus_signature(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path), "size_bytes": stat.st_size}


def cache_paths_for(corpus_path: Path):
    stem = corpus_path.stem
    tsv_path = CACHE_DIR / f"word_freqs_{stem}.tsv"
    meta_path = CACHE_DIR / f"word_freqs_{stem}.meta.json"
    return tsv_path, meta_path


def is_cache_valid(corpus_path: Path) -> bool:
    tsv_path, meta_path = cache_paths_for(corpus_path)
    if not tsv_path.exists() or not meta_path.exists():
        return False
    try:
        saved_sig = json.loads(meta_path.read_text())
    except Exception:
        return False
    current_sig = get_corpus_signature(corpus_path)
    return (
        saved_sig.get("size_bytes") == current_sig["size_bytes"]
        and saved_sig.get("path") == current_sig["path"]
    )


def prune_singletons(freq: Counter, dispersion: Counter, shape_of: dict):
    to_remove = [
        term for term, count in freq.items()
        if count == 1 and shape_of.get(term) == "glued" and " " in term
    ]
    for term in to_remove:
        del freq[term]
        dispersion.pop(term, None)
        shape_of.pop(term, None)
    return len(to_remove)


def build_frequency_table(corpus_path: Path, real_line_count: int):
    print(f"Building fresh frequency + dispersion table for:\n  {corpus_path}")
    t0 = time.time()
    freq = Counter()
    dispersion = Counter()
    shape_of = {}

    with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if MAX_LINES and i >= MAX_LINES:
                break
            tokens = line.split()
            candidates = extract_candidates(tokens)
            for cand, shape in candidates:
                freq[cand] += 1
                shape_of.setdefault(cand, shape)
            for cand in {c for c, _ in candidates}:
                dispersion[cand] += 1
            if (i + 1) % PROGRESS_EVERY == 0:
                elapsed = time.time() - t0
                print(f"  {i+1:>12,} lines | {len(freq):>10,} unique candidates | {elapsed:.0f}s")
            if (i + 1) % PRUNE_EVERY == 0:
                n_pruned = prune_singletons(freq, dispersion, shape_of)
                print(f"    -- pruned {n_pruned:,} singleton multi-word candidates ({len(freq):,} remain) --")

    n_pruned = prune_singletons(freq, dispersion, shape_of)
    print(f"Final prune: removed {n_pruned:,} remaining singleton multi-word candidates")
    lines_scanned = i + 1
    elapsed = time.time() - t0
    print(f"\nDone scanning in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"Lines scanned this run: {lines_scanned:,}")
    print(f"Unique candidates (after pruning): {len(freq):,}")
    if MAX_LINES is None and lines_scanned != real_line_count:
        print(f"\n*** WARNING: scanned {lines_scanned:,} but file has {real_line_count:,} lines. Investigate. ***")
    elif MAX_LINES is None:
        print(f"\nConfirmed: scanned all {lines_scanned:,} lines, matching real file line count.")
    return freq, dispersion, shape_of


def save_frequency_table(corpus_path: Path, freq: Counter, dispersion: Counter, shape_of: dict):
    tsv_path, meta_path = cache_paths_for(corpus_path)
    print(f"Writing TSV: {tsv_path}")
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("term\tfrequency\tdispersion\tshape\n")
        for term, count in freq.most_common():
            disp = dispersion.get(term, 0)
            shape = shape_of.get(term, "glued")
            f.write(f"{term}\t{count}\t{disp}\t{shape}\n")
    meta = get_corpus_signature(corpus_path)
    meta["n_unique_terms"] = len(freq)
    meta["build_time_unix"] = time.time()
    meta_path.write_text(json.dumps(meta, indent=2))
    size_mb = tsv_path.stat().st_size / 1e6
    print(f"Saved: {tsv_path.name}  ({size_mb:.1f} MB)")
    print(f"Saved: {meta_path.name}")


def load_frequency_table(corpus_path: Path):
    tsv_path, _ = cache_paths_for(corpus_path)
    print(f"Loading cached TSV: {tsv_path}")
    freq, dispersion, shape_of = {}, {}, {}
    with open(tsv_path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            term, count, disp, shape = line.rstrip("\n").split("\t")
            freq[term] = int(count)
            dispersion[term] = int(disp)
            shape_of[term] = shape
    print(f"Loaded {len(freq):,} candidates from cache")
    return freq, dispersion, shape_of


def get_or_build_frequency_table(corpus_path: Path):
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    print("Counting real lines in corpus file...")
    t0 = time.time()
    with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
        real_line_count = sum(1 for _ in f)
    print(f"Real line count: {real_line_count:,} (counted in {time.time()-t0:.0f}s)")

    if is_cache_valid(corpus_path):
        print("Valid cache found -- matches this exact corpus file (path + size).")
        return load_frequency_table(corpus_path)

    print("No valid cache found for this corpus -- building fresh.")
    freq, dispersion, shape_of = build_frequency_table(corpus_path, real_line_count)
    save_frequency_table(corpus_path, freq, dispersion, shape_of)
    return freq, dispersion, shape_of


if __name__ == "__main__":
    freq, dispersion, shape_of = get_or_build_frequency_table(CORPUS_PATH)

    print("\n" + "=" * 60)
    print("SANITY CHECK -- top 20 by frequency")
    print("=" * 60)
    for term, count in Counter(freq).most_common(20):
        print(f"  {term:<40} freq={count:<8} disp={dispersion[term]:<8} shape={shape_of[term]}")

    print("\n" + "=" * 60)
    print("SANITY CHECK -- reconstructed hyphen/charge counts")
    print("=" * 60)
    hyphen_examples = [t for t, s in shape_of.items() if s == "reconstructed_hyphen"]
    charge_examples = [t for t, s in shape_of.items() if s == "reconstructed_charge"]
    print(f"Total reconstructed_hyphen: {len(hyphen_examples):,}")
    print(f"Total reconstructed_charge: {len(charge_examples):,}")

    print("\n" + "=" * 60)
    print("SANITY CHECK -- structural spot-check")
    print("=" * 60)
    SPOT = ["il-6", "nf-kb", "tnf-alpha", "il-2", "ca2+", "na+", "cd4", "nad+"]
    for term in SPOT:
        if term in freq:
            print(f"  {term:<15} freq={freq[term]:<8} disp={dispersion[term]:<8} shape={shape_of[term]}")
        else:
            print(f"  {term:<15} NOT FOUND")

    print("\nML/P2.1.0 complete. Output ready for ML/P2.1.1.")
