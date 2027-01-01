"""
06_qualitative_spotcheck.py -- Tier 3: before/after tokenization examples
for a handful of injected terms, P2 vs BioGPT side by side. Not a scored
metric -- this produces a markdown table meant to go straight into a paper
figure/appendix.

Needs: P2 tokenizer (have it). BioGPT's tokenizer is optional -- downloaded
from Hugging Face if available; the table just drops that column if not.

Picks a spread of terms (shortest, longest, and a random middle sample) so
the examples aren't all trivially easy or all trivially hard.

CPU only, runs in seconds.

Run with:
    python 06_qualitative_spotcheck.py
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import load_tokenizer, get_injected_terms_from_model, content_pieces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2_tokenizer",
                     default=r"D:\TRANSFER\P2\ML\P2_FINAL_tokenizer_with_wiki\tokenizer.model")
    ap.add_argument("--n_examples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--skip_biogpt", action="store_true")
    ap.add_argument("--out_dir", default=r"..\results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sp = load_tokenizer(args.p2_tokenizer)
    # Convert back to natural text (real spaces) -- multi-word terms are
    # stored with SentencePiece's internal boundary character in place of
    # spaces; see 02_vocab_coverage.py's docstring for why this matters.
    terms = [t.replace("▁", " ") for t in get_injected_terms_from_model(args.p2_tokenizer)]
    if not terms:
        raise SystemExit("No injected terms found in the tokenizer model -- "
                          "check --p2_tokenizer points at the right file.")

    biogpt_tok = None
    if not args.skip_biogpt:
        try:
            from transformers import AutoTokenizer
            biogpt_tok = AutoTokenizer.from_pretrained("microsoft/biogpt")
        except Exception as e:
            print(f"BioGPT unavailable ({e}) -- table will show P2 only.")

    by_len = sorted(terms, key=len)
    k = max(1, args.n_examples // 3)
    shortest = by_len[:k]
    longest = by_len[-k:]
    rng = random.Random(args.seed)
    middle_pool = by_len[k:-k] if len(by_len) > 2 * k else []
    middle = rng.sample(middle_pool, min(k, len(middle_pool))) if middle_pool else []
    picked = list(dict.fromkeys(shortest + middle + longest))[:args.n_examples]

    lines = ["# Qualitative tokenization spot-check",
             "",
             f"{len(picked)} of {len(terms)} injected terms, spanning shortest/"
             f"typical/longest. P2 pieces will always be exactly 1 (that's what "
             f"injection guarantees) -- the point of this table is showing how "
             f"many pieces the SAME term costs a tokenizer that doesn't protect it.",
             ""]
    header = "| Term | P2 pieces | P2 piece count |"
    sep = "|---|---|---|"
    if biogpt_tok is not None:
        header += " BioGPT pieces | BioGPT piece count |"
        sep += "---|---|"
    lines += [header, sep]

    for term in picked:
        p2_pieces = content_pieces(sp, term)  # excludes the standalone boundary-marker piece
        row = f"| `{term}` | `{' · '.join(p2_pieces)}` | {len(p2_pieces)} |"
        if biogpt_tok is not None:
            bg_ids = biogpt_tok.encode(term, add_special_tokens=False)
            bg_pieces = biogpt_tok.convert_ids_to_tokens(bg_ids)
            row += f" `{' · '.join(bg_pieces)}` | {len(bg_pieces)} |"
        lines.append(row)

    out_path = out_dir / "06_qualitative_spotcheck.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(picked)} examples to {out_path}")
    if biogpt_tok is None:
        print("NOTE: BioGPT column omitted (no internet or BioGPT unavailable "
              "this run) -- re-run with internet access to get the side-by-side.")


if __name__ == "__main__":
    main()
