"""
Standalone tokenizer training script (v6) — SELF-HEALING approach.

Three prior attempts (exact-string dedup, then NFKC-normalized dedup)
both failed to prevent "u50 is already defined" -- and a direct search
confirmed "u50" doesn't exist anywhere in our candidate file at all.
This means the collision is happening somewhere inside SentencePiece's
own internals (likely between an auto-discovered seed piece from the
corpus and something about how larger injection lists get processed)
that isn't fully diagnosable from outside the library.

Rather than keep guessing at the exact mechanism, this version
CATCHES the error directly, parses out the exact symbol name
SentencePiece complains about, removes ANY injected term whose raw or
encoded form matches it, and automatically RETRIES -- up to several
times if needed. Every removal is logged, so you can see exactly what
got excluded and why, even without knowing the deep root cause.

Same P1-matching parameters as v3/v4/v5.

Run directly:
    python train_one_tokenizer_v6.py 20000
"""

import sys
import re
import time
import unicodedata
import sentencepiece as spm
import pandas as pd
from pathlib import Path

FREQ_TSV_PATH = Path(r"D:\TRANSFER\P2\00_inputs\corpus\word_freqs_vanilla.tsv")
TIER1_PATH    = Path(r"D:\TRANSFER\P2\00_inputs\corpus\P2.1.6_tier1_final.tsv")
OUTPUT_DIR    = Path(r"D:\TRANSFER\P2\07_tokenizers\injection_sweep")

CONTROL_SYMBOLS = [
    "<|title|>", "<|abstract|>", "<|translated|>",
    "<|background|>", "<|methods|>", "<|results|>", "<|conclusions|>",
]

COMPARISON_WORDS = {
    "less", "greater", "more", "fewer", "than", "least", "most", "equal",
    "to", "at", "approximately", "approx", "or", "up", "down", "over", "under",
}
NUMERIC_RE = re.compile(r"^\d+\.?\d*$")

MAX_RETRIES = 15
DUPLICATE_ERROR_RE = re.compile(r"(\S+) is already defined")


def is_numeric_noise(term: str) -> bool:
    words = term.split(" ")
    has_number = any(NUMERIC_RE.match(w) for w in words)
    if not has_number:
        return False
    non_numeric = [w for w in words if not NUMERIC_RE.match(w)]
    if not non_numeric:
        return True
    return all(w.lower() in COMPARISON_WORDS for w in non_numeric)


def nfkc_key(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def build_preseed(n_terms: int, extra_excluded: set):
    tier1 = pd.read_csv(TIER1_PATH, sep="\t", keep_default_na=False,
                         na_values={"domain_specificity": [""], "npmi": [""]})
    tier1 = tier1.drop_duplicates(subset="term", keep="first")
    tier1_sorted = tier1.sort_values("final_score", ascending=False)
    candidates = tier1_sorted.head(n_terms + 1000)["term"].tolist()

    kept, seen_nfkc = [], set()

    for t in candidates:
        if is_numeric_noise(t):
            continue
        encoded = t.replace(" ", "\u2581")

        if (t in extra_excluded or encoded in extra_excluded
                or t.lower() in extra_excluded or encoded.lower() in extra_excluded):
            continue

        key = nfkc_key(encoded)
        if key in seen_nfkc:
            continue
        seen_nfkc.add(key)
        kept.append(t)

        if len(kept) >= n_terms:
            break

    return [s.replace(" ", "\u2581") for s in kept]


def attempt_train(n_terms: int, model_prefix: str, excluded_terms: set):
    encoded_user_def = build_preseed(n_terms, excluded_terms)
    print(f"  Attempting with {len(encoded_user_def):,} terms "
          f"({len(excluded_terms)} previously excluded)...", flush=True)

    spm.SentencePieceTrainer.train(
        input=str(FREQ_TSV_PATH),
        input_format="tsv",
        model_prefix=model_prefix,
        model_type="unigram",
        vocab_size=42_000,
        character_coverage=0.9995,
        max_sentence_length=16384,
        shuffle_input_sentence=True,
        shrinking_factor=0.85,
        num_sub_iterations=2,
        seed_sentencepiece_size=500_000,
        pad_id=0,
        unk_id=1,
        bos_id=-1,
        eos_id=-1,
        pad_piece="<|pad|>",
        unk_piece="<|unk|>",
        control_symbols=",".join(CONTROL_SYMBOLS),
        user_defined_symbols=",".join(encoded_user_def),
        num_threads=4,
        train_extremely_large_corpus=True,
    )
    return len(encoded_user_def)


def main():
    if len(sys.argv) != 2:
        print("Usage: python train_one_tokenizer_v6.py <injection_size>")
        sys.exit(1)

    if not FREQ_TSV_PATH.exists():
        print(f"ERROR: {FREQ_TSV_PATH} not found. Run BUILD_word_freqs_vanilla.py first.")
        sys.exit(1)

    n_terms = int(sys.argv[1])
    out_dir = OUTPUT_DIR / f"tokenizer_{n_terms}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = str(out_dir / "tokenizer")

    excluded_terms = set()
    t0 = time.time()

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"\n=== ATTEMPT {attempt}/{MAX_RETRIES} ===", flush=True)
        try:
            final_count = attempt_train(n_terms, model_prefix, excluded_terms)
            elapsed = time.time() - t0
            model_path = Path(model_prefix + ".model")
            if model_path.exists():
                print(f"\nSUCCESS on attempt {attempt}: trained in {elapsed/60:.1f} min "
                      f"with {final_count:,} injected terms -> {model_path}", flush=True)
                if excluded_terms:
                    print(f"Total terms excluded across all retries to reach success: "
                          f"{len(excluded_terms)}", flush=True)
                    print(f"Excluded: {sorted(excluded_terms)}", flush=True)
                return
            else:
                print("FAILURE: model file not found after training call, no exception raised", flush=True)
                sys.exit(1)

        except RuntimeError as e:
            msg = str(e)
            match = DUPLICATE_ERROR_RE.search(msg)
            if match:
                offending = match.group(1)
                print(f"  Caught duplicate-symbol error: {offending!r} is already defined.", flush=True)
                print(f"  Excluding it and retrying...", flush=True)
                excluded_terms.add(offending)
                excluded_terms.add(offending.lower())
                continue
            else:
                print(f"  Unrecognized RuntimeError, cannot auto-fix: {msg}", flush=True)
                raise

    print(f"\nFAILURE: exhausted {MAX_RETRIES} retries without success.", flush=True)
    print(f"Terms excluded so far: {sorted(excluded_terms)}", flush=True)
    sys.exit(1)


if __name__ == "__main__":
    main()
