"""
05_baseline_tokenizer_comparison.py -- Tier 3 test: fertility + MeSH
fragmentation for PubMedBERT and SciBERT, as additional baseline
tokenizers beyond BioGPT (useful for a related-work comparison table).

Needs: the held-out corpus and MeSH file (have them locally), and the
PubMedBERT/SciBERT tokenizers, downloaded from Hugging Face on first run
(tokenizer files only, a few MB each -- not full model weights, fast).
Needs internet the first time; cached after that.

These are WordPiece tokenizers (not SentencePiece Unigram like P2's), but
fertility/fragmentation is a generic metric -- "pieces per word/term" means
the same thing regardless of the underlying algorithm.

CPU only, runs in a couple of minutes.

Run with:
    python 05_baseline_tokenizer_comparison.py
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import strip_structure_tokens, read_lines_sample, write_json

# Each entry is a list of candidate Hugging Face repo IDs to try in order --
# PubMedBERT's repo was renamed at one point (trademark reasons) and I
# can't verify from this sandbox which ID is currently canonical, so this
# tries the known variants and uses whichever one actually resolves.
BASELINES = {
    "PubMedBERT": [
        "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    ],
    "SciBERT": [
        "allenai/scibert_scivocab_uncased",
    ],
}


def fertility_and_mesh(tok, lines, mesh_terms):
    fert_vals = []
    for line in lines:
        words = line.split()
        if not words:
            continue
        n_pieces = len(tok.encode(line, add_special_tokens=False))
        fert_vals.append(n_pieces / len(words))
    mesh_vals = [len(tok.encode(t, add_special_tokens=False)) for t in mesh_terms]
    return {
        "fertility_mean": sum(fert_vals) / len(fert_vals) if fert_vals else None,
        "mesh_avg_pieces": sum(mesh_vals) / len(mesh_vals) if mesh_vals else None,
        "n_lines": len(fert_vals), "n_mesh_terms": len(mesh_vals),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout_corpus",
                     default=r"D:\TRANSFER\P2\10_full_corpus_run\corpus_heldout_true.txt")
    ap.add_argument("--mesh_file",
                     default=r"D:\TRANSFER\P2\00_inputs\baselines\mesh_full_descriptors.tsv")
    ap.add_argument("--corpus_sample_size", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out_dir", default=r"..\results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise SystemExit("pip install transformers")

    print(f"Sampling up to {args.corpus_sample_size} lines...")
    lines = [strip_structure_tokens(l) for l in
             read_lines_sample(args.heldout_corpus, args.corpus_sample_size, seed=args.seed)]

    terms = []
    with open(args.mesh_file, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        has_cols = reader.fieldnames and "original_term" in reader.fieldnames and "deinverted_variant" in reader.fieldnames
        for row in reader:
            if not row:
                continue
            if has_cols:
                # deinverted_variant is only populated for terms that needed
                # word-order de-inversion; terms already in natural order
                # only have original_term filled. Prefer deinverted_variant
                # when present, else fall back to original_term (see
                # 01_fertility_mesh_ci.py for the full note on this bug --
                # using deinverted_variant alone silently dropped most rows).
                t = row.get("deinverted_variant") or row.get("original_term")
            else:
                t = list(row.values())[0]
            if t:
                terms.append(str(t).lower())
    print(f"Loaded {len(lines)} corpus lines, {len(terms)} MeSH terms.")

    results = {}
    for name, candidate_ids in BASELINES.items():
        tok, used_id, last_err = None, None, None
        for hf_id in candidate_ids:
            print(f"\nTrying {name} ({hf_id})...")
            try:
                tok = AutoTokenizer.from_pretrained(hf_id)
                used_id = hf_id
                break
            except Exception as e:
                last_err = e
                print(f"  not found / failed: {e}")
        if tok is None:
            print(f"  FAILED to load {name} under any known repo ID. Skipping.")
            results[name] = {"error": str(last_err), "tried": candidate_ids}
            continue
        results[name] = fertility_and_mesh(tok, lines, terms)
        results[name]["hf_repo_id_used"] = used_id
        print(f"  {name} ({used_id}): fertility={results[name]['fertility_mean']:.4f}, "
              f"MeSH avg pieces={results[name]['mesh_avg_pieces']:.3f}")

    write_json(out_dir / "05_baseline_tokenizer_comparison.json", results)
    print(f"\nFor reference, P2's own numbers: fertility 1.1253, MeSH avg pieces 3.123.")
    print(f"Results written to {out_dir / '05_baseline_tokenizer_comparison.json'}")


if __name__ == "__main__":
    main()
