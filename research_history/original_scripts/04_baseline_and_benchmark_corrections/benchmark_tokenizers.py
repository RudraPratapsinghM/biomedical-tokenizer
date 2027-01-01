"""
Biomedical Tokenizer Benchmark
================================
Evaluates trained tokenizers across four clean categories.
Run this AFTER train_tokenizers.py has completed.

Input files:
  trained_tokenizers/yours_40k_warm/    your tokenizer
  trained_tokenizers/cold_32k_bpe/      ablation baseline
  trained_tokenizers/biogpt_42k/        BioGPT baseline
  corpus_preprocessed.txt               full corpus for fertility scoring

Four benchmark categories:
  A: Long single biomedical words
     Expected: 1 token in yours, 2-4 in cold/BioGPT
     Examples: phosphodiesterase, dehydrogenase, immunodeficiency

  B: Hyphenated biomedical compounds
     Expected: 1-2 tokens in yours, 3+ in cold/BioGPT
     Examples: beta-adrenergic, dose-dependent, placebo-controlled

  C: Abbreviations and short identifiers
     Expected: 1 token everywhere (easy — sanity check)
     Examples: IL-6, DNA, ATP, NADPH, CD4

  D: Multi-word clinical phrases
     Measures fertility not preservation (always multi-token)
     Examples: polymerase chain reaction, central nervous system

Metrics:
  Fertility        tokens per word on FULL corpus (every line)
  Single-token %   category A and B terms kept as one token
  Two-token %      category B terms split at hyphen only (acceptable)
  Fragmented %     3+ tokens (failure case)

Output files:
  benchmark_report.txt      human-readable — copy into your paper
  benchmark_results.json    full data for further analysis

Usage (Windows):
  python benchmark_tokenizers.py ^
      --tokenizer_dir D:\\TRANSFER\\trained_tokenizers ^
      --corpus        D:\\TRANSFER\\tokenizer_ready\\corpus_preprocessed.txt ^
      --output_dir    D:\\TRANSFER\\trained_tokenizers
"""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


# ── Benchmark term lists ───────────────────────────────────────────────────────

# Category A: Long single biomedical words
# A good biomedical tokenizer keeps these as 1 token.
# A general tokenizer fragments them into 3-6 pieces.
CATEGORY_A = [
    "phosphodiesterase",
    "dehydrogenase",
    "immunodeficiency",
    "glucuronidase",
    "aminotransferase",
    "acetyltransferase",
    "phosphatidylethanolamine",
    "hydroxymethylglutaryl",
    "cyclophosphamide",
    "dexamethasone",
    "methylprednisolone",
    "carboxypeptidase",
    "acetylcholinesterase",
    "phosphofructokinase",
    "immunoglobulin",
    "cardiomyopathy",
    "atherosclerosis",
    "glomerulonephritis",
    "encephalopathy",
    "thrombocytopenia",
]

# Category B: Hyphenated biomedical compounds
# Yours should get 1 token (whole term in preseed).
# Cold/BioGPT typically split at the hyphen = 2 tokens minimum,
# often more if subwords are further split.
CATEGORY_B = [
    "beta-adrenergic",
    "alpha-fetoprotein",
    "gamma-aminobutyric",
    "beta-galactosidase",
    "beta-lactamase",
    "alpha-tocopherol",
    "dose-dependent",
    "double-blind",
    "placebo-controlled",
    "receptor-mediated",
    "cell-mediated",
    "single-stranded",
    "double-stranded",
    "enzyme-linked",
    "membrane-bound",
    "dose-response",
    "cross-reactivity",
    "antigen-specific",
    "amino-terminal",
    "cell-surface",
]

# Category C: Abbreviations and short identifiers
# All tokenizers should handle these as 1 token.
# This is a sanity check — if yours fails here, something is wrong.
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

# Category D: Multi-word clinical phrases
# These are always multiple tokens — we measure fertility not preservation.
# Fewer total tokens per phrase = better compression of clinical concepts.
CATEGORY_D = [
    "polymerase chain reaction",
    "central nervous system",
    "acute myocardial infarction",
    "magnetic resonance imaging",
    "systemic lupus erythematosus",
    "polyacrylamide gel electrophoresis",
    "enzyme-linked immunosorbent assay",
    "randomized controlled trial",
    "blood brain barrier",
    "tumor necrosis factor",
    "epidermal growth factor",
    "coronary artery disease",
    "congestive heart failure",
    "squamous cell carcinoma",
    "cerebrospinal fluid",
    "peripheral blood mononuclear",
    "bone marrow transplantation",
    "computed tomography scan",
    "in situ hybridization",
    "high performance liquid chromatography",
]

ALL_CATEGORIES = {
    "A_long_single_words":        CATEGORY_A,
    "B_hyphenated_compounds":     CATEGORY_B,
    "C_abbreviations":            CATEGORY_C,
    "D_multiword_phrases":        CATEGORY_D,
}


# ── Tokenizer loading ──────────────────────────────────────────────────────────

def load_tokenizer(tok_dir, name):
    """
    Load a tokenizer from its directory.
    Handles both ByteLevelBPE (ours + cold) and HuggingFace (BioGPT).
    """
    tok_dir = Path(tok_dir)

    if not tok_dir.exists():
        return None

    # BioGPT: HuggingFace format
    if name == "biogpt_42k":
        try:
            from transformers import AutoTokenizer
            return AutoTokenizer.from_pretrained(str(tok_dir))
        except Exception as e:
            print(f"  Could not load {name}: {e}")
            return None

    # Ours + cold: ByteLevelBPE format
    vocab_file  = tok_dir / "vocab.json"
    merges_file = tok_dir / "merges.txt"

    if not vocab_file.exists() or not merges_file.exists():
        print(f"  Missing vocab.json or merges.txt in {tok_dir}")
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


def get_token_count(tokenizer, text, name):
    """Tokenize text and return number of tokens."""
    try:
        if name == "biogpt_42k":
            # HuggingFace tokenizer
            ids = tokenizer.encode(text, add_special_tokens=False)
            return len(ids)
        else:
            # ByteLevelBPETokenizer
            enc = tokenizer.encode(text)
            return len(enc.ids)
    except Exception:
        return -1


def get_vocab_size(tokenizer, name):
    try:
        if name == "biogpt_42k":
            return tokenizer.vocab_size
        else:
            return tokenizer.get_vocab_size()
    except Exception:
        return "unknown"


# ── Fertility on full corpus ───────────────────────────────────────────────────

def compute_fertility(tokenizer, name, corpus_path):
    """
    Compute fertility (tokens per word) on the FULL corpus.
    Streams the file line by line — no sampling, no limit.
    """
    print(f"    Computing fertility on full corpus...")
    print(f"    (reading every line of {Path(corpus_path).name})")

    t0           = time.time()
    total_tokens = 0
    total_words  = 0
    doc_count    = 0
    LOG_EVERY    = 100_000

    with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue

            n_tokens = get_token_count(tokenizer, text, name)
            n_words  = len(text.split())

            if n_tokens > 0:
                total_tokens += n_tokens
                total_words  += n_words

            doc_count += 1

            if doc_count % LOG_EVERY == 0:
                elapsed = time.time() - t0
                rate    = doc_count / elapsed if elapsed > 0 else 1
                print(f"      {doc_count:>10,} docs | "
                      f"fertility so far: {total_tokens/total_words:.4f}")

    elapsed  = time.time() - t0
    fertility = round(total_tokens / total_words, 4) if total_words else 0

    print(f"    Full corpus fertility : {fertility} tokens/word")
    print(f"    Docs processed       : {doc_count:,}")
    print(f"    Time                 : {str(timedelta(seconds=int(elapsed)))}")

    return fertility, doc_count


# ── Category benchmarks ────────────────────────────────────────────────────────

def benchmark_category(tokenizer, name, terms, category_name):
    """
    Tokenize every term in a category.
    Returns dict of term -> token count, plus summary stats.
    """
    results  = {}
    counts   = []

    for term in terms:
        n = get_token_count(tokenizer, term, name)
        results[term] = n
        if n > 0:
            counts.append(n)

    single  = sum(1 for c in counts if c == 1)
    two     = sum(1 for c in counts if c == 2)
    three_plus = sum(1 for c in counts if c >= 3)
    avg     = round(sum(counts) / len(counts), 2) if counts else 0

    return {
        "term_counts":   results,
        "single_token":  single,
        "two_token":     two,
        "three_plus":    three_plus,
        "avg_tokens":    avg,
        "total_terms":   len(terms),
        "preserved_pct": round((single + two) / len(terms) * 100, 1),
    }


# ── Main benchmark runner ──────────────────────────────────────────────────────

def run_benchmark(tokenizer_dir, corpus_path, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Biomedical Tokenizer Benchmark")
    print(f"  Tokenizer dir : {tokenizer_dir}")
    print(f"  Corpus        : {corpus_path}")
    print(f"  Started       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    # Discover available tokenizers
    tok_names = ["yours_40k_warm", "cold_32k_bpe", "biogpt_42k"]
    tokenizers = {}

    print("\nLoading tokenizers...")
    for name in tok_names:
        tok_path = Path(tokenizer_dir) / name
        tok = load_tokenizer(tok_path, name)
        if tok:
            tokenizers[name] = tok
            vs = get_vocab_size(tok, name)
            print(f"  Loaded: {name}  (vocab: {vs:,})")
        else:
            print(f"  Skipped: {name} (not found or failed to load)")

    if not tokenizers:
        print("ERROR: No tokenizers loaded. Run train_tokenizers.py first.")
        sys.exit(1)

    # Run benchmark for each tokenizer
    all_results = {}

    for name, tok in tokenizers.items():
        print(f"\n{'─'*60}")
        print(f"  Benchmarking: {name}")
        print(f"{'─'*60}")

        r = {}
        r["vocab_size"] = get_vocab_size(tok, name)

        # Fertility on full corpus
        fertility, doc_count = compute_fertility(tok, name, corpus_path)
        r["fertility_full_corpus"] = fertility
        r["docs_processed"]        = doc_count

        # Category benchmarks
        r["categories"] = {}
        for cat_name, terms in ALL_CATEGORIES.items():
            cat_results = benchmark_category(tok, name, terms, cat_name)
            r["categories"][cat_name] = cat_results
            print(f"\n    {cat_name}:")
            print(f"      Single token  : {cat_results['single_token']}/{cat_results['total_terms']}")
            print(f"      Two tokens    : {cat_results['two_token']}/{cat_results['total_terms']}")
            print(f"      Three+ tokens : {cat_results['three_plus']}/{cat_results['total_terms']}")
            print(f"      Avg tokens    : {cat_results['avg_tokens']}")
            if cat_name != "D_multiword_phrases":
                print(f"      Preserved %   : {cat_results['preserved_pct']}%")

        all_results[name] = r

    # Save JSON
    json_path = output_dir / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n  JSON saved: {json_path}")

    # Save report
    report_path = output_dir / "benchmark_report.txt"
    write_report(all_results, report_path)
    print(f"  Report saved: {report_path}")

    # Print console summary
    print_summary(all_results)


# ── Report writer ──────────────────────────────────────────────────────────────

def write_report(results, report_path):
    W = 70
    names = list(results.keys())

    with open(report_path, "w", encoding="utf-8") as f:

        def hr(ch="─"): f.write(ch * W + "\n")
        def sec(t): f.write(f"\n{t}\n"); hr()
        def row(label, vals):
            f.write(f"  {label:<38}")
            for v in vals:
                f.write(f"  {str(v):>12}")
            f.write("\n")

        f.write("=" * W + "\n")
        f.write("  BIOMEDICAL TOKENIZER BENCHMARK REPORT\n")
        f.write(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * W + "\n")

        # ── Summary table ──────────────────────────────────────────────────────
        sec("SUMMARY TABLE")
        f.write(f"  {'Metric':<38}")
        for name in names:
            f.write(f"  {name[:14]:>12}")
        f.write("\n")
        hr()

        row("Vocabulary size",
            [r["vocab_size"] for r in results.values()])

        row("Fertility (full corpus)",
            [r["fertility_full_corpus"] for r in results.values()])

        row("Docs in corpus",
            [f"{r['docs_processed']:,}" for r in results.values()])

        for cat_name, cat_label in [
            ("A_long_single_words",    "Cat A: single-token % (long words)"),
            ("B_hyphenated_compounds", "Cat B: preserved % (hyphenated)"),
            ("C_abbreviations",        "Cat C: single-token % (abbrevs)"),
        ]:
            row(cat_label,
                [f"{r['categories'][cat_name]['preserved_pct']}%"
                 for r in results.values()])

        row("Cat D: avg tokens per phrase",
            [r["categories"]["D_multiword_phrases"]["avg_tokens"]
             for r in results.values()])

        # ── Per-category detail ────────────────────────────────────────────────
        for cat_name, terms in ALL_CATEGORIES.items():
            sec(f"CATEGORY {cat_name.upper()}")

            f.write(f"  {'Term':<44}")
            for name in names:
                f.write(f"  {name[:10]:>10}")
            f.write("\n")
            hr()

            for term in terms:
                f.write(f"  {term:<44}")
                for name in names:
                    count = results[name]["categories"][cat_name]["term_counts"].get(term, "?")
                    # Flag bad results
                    flag = ""
                    if cat_name in ("A_long_single_words", "C_abbreviations"):
                        if isinstance(count, int) and count >= 3:
                            flag = "!"
                    f.write(f"  {str(count)+flag:>10}")
                f.write("\n")

            f.write("\n")
            f.write(f"  {'Single token':<44}")
            for name in names:
                v = results[name]["categories"][cat_name]["single_token"]
                t = results[name]["categories"][cat_name]["total_terms"]
                f.write(f"  {str(v)+'/'+str(t):>10}")
            f.write("\n")

            f.write(f"  {'Two tokens':<44}")
            for name in names:
                v = results[name]["categories"][cat_name]["two_token"]
                t = results[name]["categories"][cat_name]["total_terms"]
                f.write(f"  {str(v)+'/'+str(t):>10}")
            f.write("\n")

            f.write(f"  {'Three+ tokens (fragmented)':<44}")
            for name in names:
                v = results[name]["categories"][cat_name]["three_plus"]
                t = results[name]["categories"][cat_name]["total_terms"]
                f.write(f"  {str(v)+'/'+str(t):>10}")
            f.write("\n")

            if cat_name != "D_multiword_phrases":
                f.write(f"  {'Preserved % (1+2 token)':<44}")
                for name in names:
                    v = results[name]["categories"][cat_name]["preserved_pct"]
                    f.write(f"  {str(v)+'%':>10}")
                f.write("\n")

        f.write("\n" + "=" * W + "\n")
        f.write("  ! = fragmented (3+ tokens) — bad result\n")
        f.write("  Full data: benchmark_results.json\n")
        f.write("=" * W + "\n")


def print_summary(results):
    names = list(results.keys())
    print(f"\n{'='*60}")
    print(f"  BENCHMARK SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Tokenizer':<22} {'Fertility':>10} {'CatA%':>7} {'CatB%':>7} {'CatC%':>7} {'Vocab':>8}")
    print(f"  {'─'*58}")
    for name, r in results.items():
        cats = r["categories"]
        print(f"  {name:<22}"
              f"  {r['fertility_full_corpus']:>8}"
              f"  {cats['A_long_single_words']['preserved_pct']:>5}%"
              f"  {cats['B_hyphenated_compounds']['preserved_pct']:>5}%"
              f"  {cats['C_abbreviations']['preserved_pct']:>5}%"
              f"  {str(r['vocab_size']):>8}")
    print(f"{'='*60}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Biomedical Tokenizer Benchmark")
    p.add_argument("--tokenizer_dir", required=True,
                   help="Directory containing trained tokenizer subfolders")
    p.add_argument("--corpus",        required=True,
                   help="Full corpus file for fertility scoring (every line used)")
    p.add_argument("--output_dir",    required=True,
                   help="Directory to save benchmark report and JSON")
    args = p.parse_args()

    if not Path(args.corpus).exists():
        print(f"ERROR: corpus not found: {args.corpus}")
        sys.exit(1)

    run_benchmark(
        tokenizer_dir = args.tokenizer_dir,
        corpus_path   = args.corpus,
        output_dir    = args.output_dir,
    )


if __name__ == "__main__":
    main()
