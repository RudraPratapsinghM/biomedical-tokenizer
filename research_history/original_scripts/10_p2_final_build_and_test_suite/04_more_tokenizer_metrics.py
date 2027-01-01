"""
04_more_tokenizer_metrics.py -- Tier 3 "brainstormed" tokenizer-intrinsic
metrics, the ones that need no training and no external files beyond what
you already have locally: bytes-per-token (compression ratio), Renyi
efficiency, dead-vocabulary check, a numeric/dosage tokenization spot-check,
and encode->decode round-trip fidelity.

All pure counting/inference over the tokenizer + a corpus sample. CPU only,
runs in a few minutes.

CAVEAT on Renyi efficiency: this implements the metric as defined in
Zouhar et al., "Tokenization and the Noiseless Channel" (ACL 2023) --
H_alpha(token frequency distribution) / log2(vocab_size), with alpha=2.5
(that paper's recommended default, chosen for best correlation with
downstream BLEU). This is a best-effort reproduction from the paper's
description, not copied from an official reference implementation --
cross-check against the paper itself before citing an exact number in the
write-up.

CAVEAT on round-trip fidelity: SentencePiece's own normalizer intentionally
collapses runs of whitespace and trims leading/trailing whitespace before
encoding (confirmed by testing this script against a synthetic tokenizer --
a line with a stray double-space came back with a single space, which is
expected normalization, not information loss). This script normalizes
whitespace the same way on BOTH sides before comparing, so it reports real
fidelity issues (character substitutions, dropped punctuation) rather than
flagging harmless whitespace collapsing as a "mismatch."

Run with:
    python 04_more_tokenizer_metrics.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import load_tokenizer, strip_structure_tokens, content_pieces, read_lines_sample, write_json

import numpy as np

NUMERIC_DOSAGE_TEST_STRINGS = [
    "5mg/kg", "200mcg", "2.5mg", "10mg/day", "500mg twice daily",
    "0.9% NaCl", "150mEq/L", "1.5 mL", "IV 20mg/hr", "40 units/mL",
    "q.i.d.", "b.i.d.", "100,000 IU", "3.2 g/dL",
]


def renyi_efficiency(sp, lines, alpha=2.5):
    vocab_size = sp.get_piece_size()
    counts = np.zeros(vocab_size, dtype=np.int64)
    for line in lines:
        ids = content_pieces(sp, line, out_type=int)
        for i in ids:
            if 0 <= i < vocab_size:
                counts[i] += 1
    total = counts.sum()
    if total == 0:
        return None
    p = counts[counts > 0] / total
    h_alpha = (1.0 / (1.0 - alpha)) * np.log2(np.sum(p ** alpha))
    efficiency = h_alpha / np.log2(vocab_size)
    return {
        "alpha": alpha, "renyi_entropy_bits": float(h_alpha),
        "vocab_size": int(vocab_size), "efficiency": float(efficiency),
        "n_tokens_counted": int(total), "n_distinct_pieces_seen": int((counts > 0).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2_tokenizer",
                     default=r"D:\TRANSFER\P2\ML\P2_FINAL_tokenizer_with_wiki\tokenizer.model")
    ap.add_argument("--heldout_corpus",
                     default=r"D:\TRANSFER\P2\10_full_corpus_run\corpus_heldout_true.txt")
    ap.add_argument("--corpus_sample_size", type=int, default=50_000,
                     help="Larger than the CI script's default -- dead-vocab "
                          "and Renyi efficiency need broader corpus coverage "
                          "to be meaningful.")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out_dir", default=r"..\results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sp = load_tokenizer(args.p2_tokenizer)
    print(f"Sampling up to {args.corpus_sample_size} lines...")
    lines = [strip_structure_tokens(l) for l in
             read_lines_sample(args.heldout_corpus, args.corpus_sample_size, seed=args.seed)]
    print(f"Got {len(lines)} lines.")

    results = {}

    # ---------- Bytes-per-token ----------
    total_bytes, total_tokens = 0, 0
    for line in lines:
        total_bytes += len(line.encode("utf-8"))
        total_tokens += len(content_pieces(sp, line))
    results["bytes_per_token"] = {
        "total_bytes": total_bytes, "total_tokens": total_tokens,
        "bytes_per_token": total_bytes / total_tokens if total_tokens else None,
    }
    print("Bytes-per-token:", results["bytes_per_token"]["bytes_per_token"])

    # ---------- Renyi efficiency ----------
    print("Computing Renyi efficiency (alpha=2.5)...")
    results["renyi_efficiency"] = renyi_efficiency(sp, lines, alpha=2.5)
    print("Renyi efficiency:", results["renyi_efficiency"]["efficiency"]
          if results["renyi_efficiency"] else "N/A")

    # ---------- Dead-vocabulary check ----------
    vocab_size = sp.get_piece_size()
    seen = set()
    for line in lines:
        seen.update(content_pieces(sp, line, out_type=int))
    dead = vocab_size - len(seen)
    results["dead_vocabulary"] = {
        "vocab_size": vocab_size, "n_seen": len(seen), "n_dead": dead,
        "pct_dead": 100.0 * dead / vocab_size,
        "note": f"Measured over a {len(lines)}-line sample -- a larger sample "
                f"will always show fewer 'dead' pieces (rare pieces just "
                f"haven't appeared yet), so report the sample size alongside "
                f"this number.",
    }
    print(f"Dead vocabulary: {results['dead_vocabulary']['pct_dead']:.2f}% "
          f"({dead}/{vocab_size}) unseen in this sample.")

    # ---------- Round-trip fidelity ----------
    def normalize_ws(s):
        return " ".join(s.split())  # collapse/trim whitespace -- see docstring caveat

    mismatches = []
    exact = 0
    for line in lines:
        decoded = sp.decode(sp.encode(line, out_type=int))
        if normalize_ws(decoded) == normalize_ws(line):
            exact += 1
        elif len(mismatches) < 25:
            mismatches.append({"original": line, "decoded": decoded})
    results["round_trip_fidelity"] = {
        "n_lines": len(lines), "n_exact_match": exact,
        "pct_exact_match": 100.0 * exact / len(lines) if lines else None,
        "sample_mismatches": mismatches,
    }
    print(f"Round-trip fidelity: {results['round_trip_fidelity']['pct_exact_match']:.2f}% exact match.")

    write_json(out_dir / "04_more_tokenizer_metrics.json", results)

    # ---------- Numeric/dosage spot-check (qualitative, own file) ----------
    lines_out = ["| Test string | P2 tokenizer pieces |", "|---|---|"]
    for s in NUMERIC_DOSAGE_TEST_STRINGS:
        pieces = sp.encode(s, out_type=str)
        lines_out.append(f"| `{s}` | `{' · '.join(pieces)}` |")
    (out_dir / "04_numeric_dosage_spotcheck.md").write_text("\n".join(lines_out), encoding="utf-8")
    print(f"Numeric/dosage spot-check written to "
          f"{out_dir / '04_numeric_dosage_spotcheck.md'} -- read it, this one's "
          f"qualitative (no pass/fail), useful for a paper figure/table.")


if __name__ == "__main__":
    main()
