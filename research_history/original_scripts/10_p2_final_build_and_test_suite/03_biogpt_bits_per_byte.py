"""
03_biogpt_bits_per_byte.py -- Tier 1 test: BioGPT's own half of the
bits-per-byte comparison (BioGPT vs Model B vs Model C).

This computes ONLY BioGPT's number -- Model B/C's numbers can't exist
until the 347M training run (on your friend's machine) finishes. Getting
BioGPT's number ready now means that comparison is a 2-line calculation,
not a multi-hour job, the moment the trained checkpoints come back.

Needs: the fresh 2026 eval corpus (have it locally), and BioGPT's full
model + tokenizer, downloaded from Hugging Face on first run (~1.5GB,
one-time). Needs internet; cached after that.

THIS IS THE SLOW ONE. Model inference, not counting -- on CPU, a few
thousand short PubMed abstracts through a 345M-parameter model realistically
takes HOURS, not minutes. Designed to run unattended overnight:
  - Writes results incrementally (one row per document) so progress isn't
    lost if interrupted.
  - Safe to stop (Ctrl+C) and re-run later -- it skips documents already
    in the results file and picks up where it left off.
  - Use --limit to do a small smoke-test run first (recommended) before
    committing to the full corpus overnight.

Procedure matches the locked methodology in paper-1-evaluation-plan.md
exactly: BioGPT's own tokenizer, input format f"{title_tok}. {abstract_tok}"
(plain, no structure markup -- that's P2's framing, not BioGPT's), bits
summed as -log2(prob) per token, divided by the raw UTF-8 byte length of
title_tok+abstract_tok ONLY (not the added ". " connector).

Run with (small smoke test first):
    python 03_biogpt_bits_per_byte.py --limit 20
Then, once that looks right, the real (overnight) run:
    python 03_biogpt_bits_per_byte.py
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import write_json

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_corpus",
                     default=r"D:\TRANSFER\P2\00_inputs\corpus\pubmed_2026_eval_sample.tsv")
    ap.add_argument("--out_dir", default=r"..\results")
    ap.add_argument("--limit", type=int, default=None,
                     help="Only process this many documents (smoke test). "
                          "Omit for the real full-corpus run.")
    ap.add_argument("--checkpoint_every", type=int, default=25,
                     help="Flush results to disk every N documents.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "03_biogpt_bits_per_byte.csv"

    print("Loading BioGPT (tokenizer + full model, ~1.5GB download on first "
          "run)... this can take a few minutes the first time.")
    from transformers import AutoTokenizer, BioGptForCausalLM
    tok = AutoTokenizer.from_pretrained("microsoft/biogpt")
    model = BioGptForCausalLM.from_pretrained("microsoft/biogpt")
    model.eval()
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 4))
    print("BioGPT loaded.")

    # Resume support: skip pmids already done.
    done_pmids = set()
    if results_csv.exists():
        with open(results_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                done_pmids.add(row["pmid"])
        print(f"Found existing results for {len(done_pmids)} documents -- resuming.")

    write_header = not results_csv.exists()
    f_out = open(results_csv, "a", encoding="utf-8", newline="")
    writer = csv.writer(f_out)
    if write_header:
        writer.writerow(["pmid", "total_bits", "byte_len", "bits_per_byte"])

    n_processed, n_skipped = 0, 0
    t0 = time.time()
    with open(args.eval_corpus, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            pmid = row.get("pmid", "")
            if pmid in done_pmids:
                n_skipped += 1
                continue
            title_tok = row.get("title_tok", "") or ""
            abstract_tok = row.get("abstract_tok", "") or ""
            if not title_tok and not abstract_tok:
                continue

            text = f"{title_tok}. {abstract_tok}"
            byte_len = len((title_tok + abstract_tok).encode("utf-8"))
            if byte_len == 0:
                continue

            inputs = tok(text, return_tensors="pt", truncation=True, max_length=1024)
            input_ids = inputs["input_ids"]
            if input_ids.shape[1] < 2:
                continue

            with torch.no_grad():
                logits = model(input_ids=input_ids).logits  # (1, seq_len, vocab)
                log_probs = torch.log_softmax(logits[0, :-1, :], dim=-1)  # predict token t from t-1
                target_ids = input_ids[0, 1:]
                token_log_probs = log_probs.gather(1, target_ids.unsqueeze(1)).squeeze(1)
                total_bits = float(-token_log_probs.sum() / math.log(2))

            bits_per_byte = total_bits / byte_len
            writer.writerow([pmid, total_bits, byte_len, bits_per_byte])
            n_processed += 1

            if n_processed % args.checkpoint_every == 0:
                f_out.flush()
                elapsed = time.time() - t0
                rate = n_processed / elapsed if elapsed > 0 else 0
                print(f"  {n_processed} docs done this run "
                      f"({n_skipped} skipped as already-done) -- "
                      f"{rate:.2f} docs/sec, {elapsed/60:.1f} min elapsed")

            if args.limit and n_processed >= args.limit:
                print(f"Hit --limit {args.limit}, stopping (smoke test mode).")
                break

    f_out.close()
    print(f"\nDone this run: {n_processed} documents processed, "
          f"{n_skipped} already-done skipped. Results: {results_csv}")

    # Aggregate summary over the WHOLE results file (all runs combined).
    total_bits_sum, byte_len_sum, ratios = 0.0, 0, []
    with open(results_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total_bits_sum += float(row["total_bits"])
            byte_len_sum += int(row["byte_len"])
            ratios.append(float(row["bits_per_byte"]))

    if byte_len_sum > 0:
        aggregate_bpb = total_bits_sum / byte_len_sum
        mean_of_ratios = sum(ratios) / len(ratios)
        summary = {
            "n_documents": len(ratios),
            "bits_per_byte_aggregate": aggregate_bpb,
            "bits_per_byte_mean_of_ratios": mean_of_ratios,
            "note": "aggregate (sum of bits / sum of bytes) is the standard "
                    "definition and the one to report; mean-of-ratios is given "
                    "for reference only.",
        }
        write_json(out_dir / "03_biogpt_bits_per_byte_summary.json", summary)
        print(f"\nBioGPT bits-per-byte (aggregate, n={len(ratios)}): {aggregate_bpb:.4f}")
        if len(ratios) < 4985:
            print("NOTE: this isn't the full eval corpus yet (4,985 docs) -- "
                  "re-run without --limit (or just run again) to keep going; "
                  "it will resume from here, not restart.")


if __name__ == "__main__":
    main()
