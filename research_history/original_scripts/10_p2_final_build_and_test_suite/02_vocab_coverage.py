"""
02_vocab_coverage.py -- Tier 1 test: % of the 2,000 injected medical terms
that land as a single token vs. split across pieces.

Needs only the P2 tokenizer's .model file -- nothing else. The list of
2,000 injected terms is read directly out of the tokenizer's own model
proto (every piece registered with type USER_DEFINED, minus the 8
structure tokens) rather than depending on the original
terms_floor200_N2000.txt file being present on this machine. See
common.get_injected_terms_from_model for how/why.

By construction, every one of these terms should land as exactly 1 CONTENT
token (that's what registering something as a user_defined_symbol
guarantees) -- so this is really a consistency self-test more than a
discovery test: it exists to catch encoding bugs (whitespace/unicode
mismatches) rather than to find a gap. If the pass rate isn't ~100%,
that's a real bug worth chasing, not an expected result.

IMPORTANT counting detail (caught by testing this script against a
synthetic tokenizer before shipping it): multi-word terms are stored in
the model with their internal space replaced by SentencePiece's own
boundary character ("▁"), per this project's build convention. A raw
`sp.encode(term)` on such a term returns TWO pieces -- a standalone leading
boundary-marker piece, then the real atomic term piece -- which would
wrongly report every multi-word term as "not single-token" if counted
naively. This is the exact same boundary-marker pitfall already documented
in learnings.md for fertility counting. This script uses the same
boundary-marker-excluding counting logic (common.content_pieces) for that
reason -- do not swap it for a raw sp.encode() call.

CPU only, runs in seconds.

Run with:
    python 02_vocab_coverage.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import load_tokenizer, get_injected_terms_from_model, content_pieces, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2_tokenizer",
                     default=r"D:\TRANSFER\P2\ML\P2_FINAL_tokenizer_with_wiki\tokenizer.model")
    ap.add_argument("--out_dir", default=r"..\results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sp = load_tokenizer(args.p2_tokenizer)
    terms = get_injected_terms_from_model(args.p2_tokenizer)
    print(f"Found {len(terms)} injected terms in the tokenizer's vocab "
          f"(expected ~2,000 -- if this is far off, the wrong tokenizer "
          f"file was likely pointed at).")

    single_token = 0
    failures = []
    for raw_term in terms:
        # Stored form may have internal boundary characters in place of
        # spaces for multi-word terms -- convert back to natural text
        # before testing (see docstring note above).
        natural = raw_term.replace("▁", " ")
        pieces = content_pieces(sp, natural)
        if len(pieces) == 1:
            single_token += 1
        else:
            failures.append({"term": natural, "piece_count": len(pieces), "pieces": pieces})

    coverage_pct = 100.0 * single_token / len(terms) if terms else 0.0
    results = {
        "n_injected_terms_found": len(terms),
        "n_single_token": single_token,
        "coverage_pct": coverage_pct,
        "n_failures": len(failures),
        "failures": failures[:50],  # cap in case there are many
    }
    write_json(out_dir / "02_vocab_coverage.json", results)

    # Also dump the extracted term list for inspection / reuse by other scripts.
    with open(out_dir / "injected_terms_extracted.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(terms))

    print(f"\nCoverage: {single_token}/{len(terms)} ({coverage_pct:.2f}%) "
          f"land as a single token.")
    if failures:
        print(f"{len(failures)} term(s) did NOT land as a single token -- "
              f"see 02_vocab_coverage.json for details. This is worth "
              f"investigating, not expected.")
    else:
        print("All injected terms land as a single token, as expected.")


if __name__ == "__main__":
    main()
