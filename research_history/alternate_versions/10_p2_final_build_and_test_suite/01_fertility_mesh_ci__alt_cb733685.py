"""
01_fertility_mesh_ci.py -- Tier 2 test: statistical significance / CI on
fertility and MeSH fragmentation (P2 tokenizer vs BioGPT's own tokenizer).

What this answers: the existing fertility (1.1253) and MeSH (3.123) numbers
for the P2 tokenizer are point estimates. This puts a 95% confidence
interval around them, and around the gap vs. BioGPT, via bootstrap
resampling -- so "P2 beats BioGPT" can be backed by "...and the gap is
real, not sampling noise" in the paper.

Needs: P2 tokenizer (have it locally), the held-out corpus and MeSH file
(have them locally), and BioGPT's tokenizer, which this script downloads
on first run via Hugging Face (just the tokenizer files, a few MB -- NOT
the full model weights, so this is fast even on a normal connection).
Needs internet the first time; cached by Hugging Face after that.

CPU only. Runs in a few minutes, not hours -- this is pure counting over a
sample of the corpus, not model inference.

Run with (defaults match this project's real local paths):
    python 01_fertility_mesh_ci.py
Override any default with flags, e.g.:
    python 01_fertility_mesh_ci.py --corpus_sample_size 50000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    load_tokenizer, strip_structure_tokens, content_pieces,
    read_lines_sample, write_json, append_log,
)

import numpy as np


def biogpt_pieces(tok, text):
    """Token count for BioGPT's tokenizer. BioGPT's own pipeline normally
    expects Moses-pretokenized input; this script feeds it plain text
    (same text P2 sees), so treat this as a CI companion to the
    already-established BioGPT fertility figure (~1.18), not a from-scratch
    re-derivation under BioGPT's exact original preprocessing -- note this
    caveat if citing this script's BioGPT number directly in the paper.
    """
    return len(tok.encode(text, add_special_tokens=False))


def bootstrap_ci(values_a, values_b, n_iters, seed):
    """Paired bootstrap: resample the SAME indices for both arrays each
    iteration (so the difference is a paired difference, not independent
    noise), return (mean_a, ci_a, mean_b, ci_b, mean_diff, ci_diff)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    n = len(a)
    boot_a = np.empty(n_iters)
    boot_b = np.empty(n_iters)
    for i in range(n_iters):
        idx = rng.integers(0, n, size=n)
        boot_a[i] = a[idx].mean()
        boot_b[i] = b[idx].mean()
    boot_diff = boot_a - boot_b

    def ci(arr):
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "mean_a": float(a.mean()), "ci_a": ci(boot_a),
        "mean_b": float(b.mean()), "ci_b": ci(boot_b),
        "mean_diff_a_minus_b": float((a - b).mean()) if len(a) == len(b) else float(boot_diff.mean()),
        "ci_diff": ci(boot_diff),
        "n_bootstrap_iters": n_iters, "n_samples": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2_tokenizer",
                     default=r"D:\TRANSFER\P2\ML\P2_FINAL_tokenizer_with_wiki\tokenizer.model")
    ap.add_argument("--heldout_corpus",
                     default=r"D:\TRANSFER\P2\10_full_corpus_run\corpus_heldout_true.txt")
    ap.add_argument("--mesh_file",
                     default=r"D:\TRANSFER\P2\00_inputs\baselines\mesh_full_descriptors.tsv")
    ap.add_argument("--corpus_sample_size", type=int, default=20_000,
                     help="Lines reservoir-sampled from the held-out corpus. The "
                          "full file is large; this subsample is what the CI is "
                          "computed over -- report this sample size alongside the "
                          "CI in the paper.")
    ap.add_argument("--bootstrap_iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--skip_biogpt", action="store_true",
                     help="Skip BioGPT comparison (e.g. no internet right now). "
                          "Still computes P2-only fertility/MeSH CIs.")
    ap.add_argument("--out_dir", default=r"..\results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "01_fertility_mesh_ci.log"

    sp = load_tokenizer(args.p2_tokenizer)
    append_log(log_path, f"P2 tokenizer loaded: {args.p2_tokenizer}")

    biogpt_tok = None
    if not args.skip_biogpt:
        try:
            from transformers import AutoTokenizer
            biogpt_tok = AutoTokenizer.from_pretrained("microsoft/biogpt")
            append_log(log_path, "BioGPT tokenizer downloaded/loaded OK.")
        except Exception as e:
            print(f"Could not load BioGPT tokenizer ({e}). Continuing with "
                  f"P2-only numbers. Re-run with internet access for the "
                  f"BioGPT comparison, or pass --skip_biogpt to silence this.")
            append_log(log_path, f"BioGPT tokenizer FAILED to load: {e}")

    # ---------- Fertility (held-out corpus) ----------
    print(f"Sampling up to {args.corpus_sample_size} lines from the held-out corpus...")
    lines = read_lines_sample(args.heldout_corpus, args.corpus_sample_size, seed=args.seed)
    print(f"Got {len(lines)} lines. Computing fertility...")

    p2_fert, bg_fert = [], []
    for line in lines:
        plain = strip_structure_tokens(line)
        words = plain.split()
        if not words:
            continue
        p2_fert.append(len(content_pieces(sp, plain)) / len(words))
        if biogpt_tok is not None:
            bg_fert.append(biogpt_pieces(biogpt_tok, plain) / len(words))

    results = {"corpus_sample_size_actual": len(p2_fert)}
    if biogpt_tok is not None and len(bg_fert) == len(p2_fert):
        results["fertility"] = bootstrap_ci(p2_fert, bg_fert, args.bootstrap_iters, args.seed)
    else:
        arr = np.asarray(p2_fert)
        rng = np.random.default_rng(args.seed)
        boot = np.array([arr[rng.integers(0, len(arr), len(arr))].mean()
                          for _ in range(args.bootstrap_iters)])
        results["fertility"] = {
            "mean_p2_only": float(arr.mean()),
            "ci_p2_only": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n_bootstrap_iters": args.bootstrap_iters, "n_samples": len(arr),
            "note": "BioGPT comparison skipped/unavailable this run.",
        }
    print("Fertility CI:", results["fertility"])

    # ---------- MeSH fragmentation ----------
    print("Loading MeSH file and computing fragmentation...")
    import csv
    terms = []
    with open(args.mesh_file, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        has_cols = reader.fieldnames and "original_term" in reader.fieldnames and "deinverted_variant" in reader.fieldnames
        for row in reader:
            if not row:
                continue
            if has_cols:
                # deinverted_variant is only populated for terms that needed
                # word-order de-inversion (e.g. "Diseases, Lung" -> "Lung
                # Diseases"); terms already in natural order only have
                # original_term filled. Prefer deinverted_variant when present,
                # else fall back to original_term -- using deinverted_variant
                # alone silently drops most of the file (this was the bug:
                # 3,860 terms loaded instead of ~27,455).
                t = row.get("deinverted_variant") or row.get("original_term")
            else:
                t = list(row.values())[0]
            if t:
                terms.append(str(t).lower())
    print(f"Loaded {len(terms)} MeSH terms.")

    p2_mesh = [len(content_pieces(sp, t)) for t in terms]
    bg_mesh = []
    if biogpt_tok is not None:
        bg_mesh = [len(biogpt_tok.encode(t, add_special_tokens=False)) for t in terms]

    if biogpt_tok is not None and len(bg_mesh) == len(p2_mesh):
        results["mesh"] = bootstrap_ci(p2_mesh, bg_mesh, args.bootstrap_iters, args.seed)
    else:
        arr = np.asarray(p2_mesh, dtype=float)
        rng = np.random.default_rng(args.seed)
        boot = np.array([arr[rng.integers(0, len(arr), len(arr))].mean()
                          for _ in range(args.bootstrap_iters)])
        results["mesh"] = {
            "mean_p2_only": float(arr.mean()),
            "ci_p2_only": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n_bootstrap_iters": args.bootstrap_iters, "n_samples": len(arr),
            "note": "BioGPT comparison skipped/unavailable this run.",
        }
    print("MeSH CI:", results["mesh"])

    write_json(out_dir / "01_fertility_mesh_ci.json", results)
    print(f"\nDone. See {out_dir / '01_fertility_mesh_ci.json'} for full results.")
    if biogpt_tok is None:
        print("NOTE: BioGPT comparison was skipped -- re-run with internet access "
              "to get the P2-vs-BioGPT CI, not just P2-alone.")


if __name__ == "__main__":
    main()
