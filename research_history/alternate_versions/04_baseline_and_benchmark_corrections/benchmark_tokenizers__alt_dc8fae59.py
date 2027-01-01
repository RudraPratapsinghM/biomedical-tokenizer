"""
Biomedical Tokenizer Benchmark
================================
Evaluates trained tokenizers. Run AFTER train_tokenizers.py.

Four benchmark categories:
  A: Long single biomedical words     (1 token = good)
  B: Hyphenated biomedical compounds  (1-2 tokens = good, Moses splits these)
  C: Abbreviations                    (1 token = good, sanity check)
  D: Multi-word clinical phrases      (measures avg tokens per phrase)

Fertility: tokens per word on FULL corpus — every line, no sampling.

Usage (Windows):
  python benchmark_tokenizers.py ^
      --tokenizer_dir D:\\TRANSFER\\trained_tokenizers ^
      --corpus        D:\\TRANSFER\\tokenizer_ready\\corpus_moses.txt ^
      --output_dir    D:\\TRANSFER\\trained_tokenizers
"""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


# ── Benchmark term lists ───────────────────────────────────────────────────────

CATEGORY_A = [
    "phosphodiesterase", "dehydrogenase", "immunodeficiency",
    "glucuronidase", "aminotransferase", "acetyltransferase",
    "phosphatidylethanolamine", "hydroxymethylglutaryl",
    "cyclophosphamide", "dexamethasone", "methylprednisolone",
    "carboxypeptidase", "acetylcholinesterase", "phosphofructokinase",
    "immunoglobulin", "cardiomyopathy", "atherosclerosis",
    "glomerulonephritis", "encephalopathy", "thrombocytopenia",
]

# Note: after Moses preprocessing these are split to "beta - adrenergic"
# so 3 tokens is the expected GOOD result for yours and cold
# BioGPT also gets 3 because Moses splits at hyphens
# The question is whether each PIECE is a clean meaningful unit
CATEGORY_B = [
    "beta - adrenergic", "alpha - fetoprotein", "gamma - aminobutyric",
    "beta - galactosidase", "beta - lactamase", "alpha - tocopherol",
    "dose - dependent", "double - blind", "placebo - controlled",
    "receptor - mediated", "cell - mediated", "single - stranded",
    "double - stranded", "enzyme - linked", "membrane - bound",
    "dose - response", "cross - reactivity", "antigen - specific",
    "amino - terminal", "cell - surface",
]

# Also test the raw hyphenated forms to show Moses effect
CATEGORY_B_RAW = [
    "beta-adrenergic", "alpha-fetoprotein", "gamma-aminobutyric",
    "beta-galactosidase", "beta-lactamase", "dose-dependent",
    "double-blind", "placebo-controlled", "receptor-mediated",
    "single-stranded",
]

CATEGORY_C = [
    "DNA", "RNA", "mRNA", "tRNA",
    "ATP", "ADP", "AMP", "GTP",
    "NADPH", "NADH", "NAD", "CoA",
    "EDTA", "NaCl", "cAMP",
    "IL-6", "IL-2", "IL-1", "IL-4",
    "CD4", "CD8", "CD3", "CD45",
    "p53", "IGF-1", "AP-1", "P450",
    "LDL", "HDL", "CO2", "O2",
]

CATEGORY_D = [
    "polymerase chain reaction",
    "central nervous system",
    "acute myocardial infarction",
    "magnetic resonance imaging",
    "systemic lupus erythematosus",
    "polyacrylamide gel electrophoresis",
    "enzyme - linked immunosorbent assay",
    "randomized controlled trial",
    "blood brain barrier",
    "tumor necrosis factor",
    "epidermal growth factor",
    "coronary artery disease",
    "congestive heart failure",
    "squamous cell carcinoma",
    "cerebrospinal fluid",
    "bone marrow transplantation",
    "computed tomography scan",
    "in situ hybridization",
    "high performance liquid chromatography",
    "peripheral blood mononuclear cells",
]

ALL_CATEGORIES = {
    "A_long_single_words":        CATEGORY_A,
    "B_hyphenated_moses":         CATEGORY_B,
    "B_hyphenated_raw":           CATEGORY_B_RAW,
    "C_abbreviations":            CATEGORY_C,
    "D_multiword_phrases":        CATEGORY_D,
}


# ── Tokenizer loading ──────────────────────────────────────────────────────────

def load_tokenizer(tok_dir, name):
    tok_dir = Path(tok_dir)
    if not tok_dir.exists():
        return None

    if name == "biogpt_42k":
        try:
            from transformers import AutoTokenizer
            # use_fast=False forces slow SentencePiece tokenizer
            # works without needing fast tokenizer conversion
            return AutoTokenizer.from_pretrained(
                str(tok_dir), use_fast=False
            )
        except Exception as e:
            print(f"  Could not load {name}: {e}")
            return None

    vocab_file  = tok_dir / "vocab.json"
    merges_file = tok_dir / "merges.txt"
    if not vocab_file.exists() or not merges_file.exists():
        return None

    try:
        from tokenizers import ByteLevelBPETokenizer
        return ByteLevelBPETokenizer(
            vocab  = str(vocab_file),
            merges = str(merges_file),
        )
    except Exception as e:
        print(f"  Could not load {name}: {e}")
        return None


def count_tokens(tok, text, name):
    try:
        if name == "biogpt_42k":
            ids = tok.encode(text, add_special_tokens=False)
            return len(ids)
        else:
            return len(tok.encode(text).ids)
    except Exception:
        return -1


def get_vocab_size(tok, name):
    try:
        if name == "biogpt_42k":
            return tok.vocab_size
        return tok.get_vocab_size()
    except Exception:
        return "unknown"


# ── Full corpus fertility ──────────────────────────────────────────────────────

def compute_fertility(tok, name, corpus_path):
    print(f"    Computing fertility — reading every line of corpus...")

    t0           = time.time()
    total_tokens = 0
    total_words  = 0
    doc_count    = 0
    LOG_EVERY    = 100_000

    with open(corpus_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            n = count_tokens(tok, text, name)
            w = len(text.split())
            if n > 0:
                total_tokens += n
                total_words  += w
            doc_count += 1
            if doc_count % LOG_EVERY == 0:
                elapsed = time.time() - t0
                rate    = doc_count / elapsed if elapsed > 0 else 1
                print(f"      {doc_count:>10,} docs | "
                      f"fertility so far: "
                      f"{total_tokens/total_words:.4f}")

    elapsed   = time.time() - t0
    fertility = round(total_tokens / total_words, 4) if total_words else 0
    print(f"    Full corpus fertility : {fertility}")
    print(f"    Docs processed       : {doc_count:,}")
    print(f"    Time                 : "
          f"{str(timedelta(seconds=int(elapsed)))}")
    return fertility, doc_count


# ── Category benchmark ─────────────────────────────────────────────────────────

def bench_category(tok, name, terms):
    results = {}
    counts  = []
    for term in terms:
        n = count_tokens(tok, term, name)
        results[term] = n
        if n > 0:
            counts.append(n)
    total = len(terms)
    single    = sum(1 for c in counts if c == 1)
    two       = sum(1 for c in counts if c == 2)
    three     = sum(1 for c in counts if c == 3)
    four_plus = sum(1 for c in counts if c >= 4)
    avg       = round(sum(counts) / len(counts), 2) if counts else 0
    return {
        "term_counts":  results,
        "single":       single,
        "two":          two,
        "three":        three,
        "four_plus":    four_plus,
        "avg_tokens":   avg,
        "total":        total,
        "preserved_pct": round((single + two) / total * 100, 1),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def run_benchmark(tokenizer_dir, corpus_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Biomedical Tokenizer Benchmark")
    print(f"  Tokenizers : {tokenizer_dir}")
    print(f"  Corpus     : {corpus_path}")
    print(f"  Started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    # Load tokenizers
    tok_names  = ["yours_44k_warm", "cold_44k_bpe", "biogpt_42k"]
    tokenizers = {}

    print("\nLoading tokenizers...")
    for name in tok_names:
        tok = load_tokenizer(Path(tokenizer_dir) / name, name)
        if tok:
            tokenizers[name] = tok
            print(f"  Loaded : {name}  "
                  f"(vocab: {get_vocab_size(tok, name):,})")
        else:
            print(f"  Skipped: {name} (not found)")

    if not tokenizers:
        print("ERROR: no tokenizers loaded.")
        sys.exit(1)

    all_results = {}

    for name, tok in tokenizers.items():
        print(f"\n{'─'*60}")
        print(f"  Benchmarking: {name}")
        print(f"{'─'*60}")

        r = {"vocab_size": get_vocab_size(tok, name)}

        # Full corpus fertility
        fertility, doc_count = compute_fertility(tok, name, corpus_path)
        r["fertility"] = fertility
        r["docs"]      = doc_count

        # Category benchmarks
        r["categories"] = {}
        for cat_name, terms in ALL_CATEGORIES.items():
            cat = bench_category(tok, name, terms)
            r["categories"][cat_name] = cat

            print(f"\n    {cat_name}  ({cat['total']} terms)")
            print(f"      1 token   : {cat['single']}")
            print(f"      2 tokens  : {cat['two']}")
            print(f"      3 tokens  : {cat['three']}")
            print(f"      4+ tokens : {cat['four_plus']}")
            print(f"      avg       : {cat['avg_tokens']}")
            if "multiword" not in cat_name and "raw" not in cat_name:
                print(f"      preserved : {cat['preserved_pct']}%")

        all_results[name] = r

    # Save JSON
    json_path = output_dir / "benchmark_results.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Save report
    report_path = output_dir / "benchmark_report.txt"
    write_report(all_results, report_path)

    print(f"\n  JSON   : {json_path}")
    print(f"  Report : {report_path}")

    print_summary(all_results)


def write_report(results, path):
    W     = 72
    names = list(results.keys())

    with open(path, 'w', encoding='utf-8') as f:
        def hr(): f.write("─" * W + "\n")
        def sec(t):
            f.write(f"\n{t}\n"); hr()

        f.write("=" * W + "\n")
        f.write("  BIOMEDICAL TOKENIZER BENCHMARK REPORT\n")
        f.write(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * W + "\n")

        sec("SUMMARY")
        f.write(f"  {'Metric':<40}")
        for n in names:
            f.write(f"  {n[:14]:>14}")
        f.write("\n"); hr()

        def row(label, vals):
            f.write(f"  {label:<40}")
            for v in vals:
                f.write(f"  {str(v):>14}")
            f.write("\n")

        row("Vocabulary size",
            [r["vocab_size"] for r in results.values()])
        row("Fertility (full corpus)",
            [r["fertility"] for r in results.values()])
        row("Docs processed",
            [f"{r['docs']:,}" for r in results.values()])
        row("Cat A preserved % (long words)",
            [f"{r['categories']['A_long_single_words']['preserved_pct']}%"
             for r in results.values()])
        row("Cat B preserved % (hyphen moses)",
            [f"{r['categories']['B_hyphenated_moses']['preserved_pct']}%"
             for r in results.values()])
        row("Cat B avg tokens (hyphen raw)",
            [r['categories']['B_hyphenated_raw']['avg_tokens']
             for r in results.values()])
        row("Cat C preserved % (abbrevs)",
            [f"{r['categories']['C_abbreviations']['preserved_pct']}%"
             for r in results.values()])
        row("Cat D avg tokens (phrases)",
            [r['categories']['D_multiword_phrases']['avg_tokens']
             for r in results.values()])

        # Per-term detail for each category
        for cat_name, terms in ALL_CATEGORIES.items():
            sec(f"CATEGORY {cat_name.upper()}")
            f.write(f"  {'Term':<46}")
            for n in names:
                f.write(f"  {n[:10]:>10}")
            f.write("\n"); hr()
            for term in terms:
                f.write(f"  {term:<46}")
                for n in names:
                    c = results[n]["categories"][cat_name][
                        "term_counts"].get(term, "?")
                    flag = "!" if isinstance(c, int) and c >= 4 else ""
                    f.write(f"  {str(c)+flag:>10}")
                f.write("\n")

        f.write("\n" + "=" * W + "\n")
        f.write("  ! = 4+ tokens (fragmented)\n")
        f.write("=" * W + "\n")


def print_summary(results):
    print(f"\n{'='*60}")
    print(f"  BENCHMARK SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Tokenizer':<22} "
          f"{'Fertility':>10} "
          f"{'CatA%':>7} "
          f"{'CatB%':>7} "
          f"{'CatC%':>7} "
          f"{'Vocab':>8}")
    print(f"  {'─'*58}")
    for name, r in results.items():
        c = r["categories"]
        print(f"  {name:<22}"
              f"  {r['fertility']:>8}"
              f"  {c['A_long_single_words']['preserved_pct']:>5}%"
              f"  {c['B_hyphenated_moses']['preserved_pct']:>5}%"
              f"  {c['C_abbreviations']['preserved_pct']:>5}%"
              f"  {str(r['vocab_size']):>8}")
    print(f"{'='*60}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer_dir", required=True)
    p.add_argument("--corpus",        required=True)
    p.add_argument("--output_dir",    required=True)
    args = p.parse_args()

    if not Path(args.corpus).exists():
        print(f"ERROR: corpus not found: {args.corpus}")
        sys.exit(1)

    run_benchmark(args.tokenizer_dir, args.corpus, args.output_dir)


if __name__ == "__main__":
    main()
