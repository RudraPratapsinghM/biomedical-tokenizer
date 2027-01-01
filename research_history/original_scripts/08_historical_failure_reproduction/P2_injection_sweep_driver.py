"""
P2 — Injection Size Sweep, DRIVER (Jupyter-safe version)

Fixes the kernel-crashing problem: each tokenizer is trained as a
SEPARATE SUBPROCESS via train_one_tokenizer.py, exactly matching P1's
own established practice ("Runs as subprocess so OOM cannot kill the
Colab kernel"). If one training run crashes or runs out of memory,
it dies in its own isolated process -- this driver, and your Jupyter
kernel, stay alive and move on to the next size.

Run this IN Jupyter/notebook. train_one_tokenizer.py must be in the
same folder (or update TRAIN_SCRIPT path below).
"""

import subprocess
import sys
import time
import sentencepiece as spm
import pandas as pd
from pathlib import Path

# ---------------- Config ----------------
CORPUS_PATH   = Path(r"D:\TRANSFER\P2\00_inputs\corpus\corpus_moses_vanilla.txt")
OUTPUT_DIR    = Path(r"D:\TRANSFER\P2\07_tokenizers\injection_sweep")
TRAIN_SCRIPT  = Path(r"D:\TRANSFER\P2\09_scripts\train_one_tokenizer.py")  # update if placed elsewhere

FERTILITY_SAMPLE_LINES = 50_000
CANDIDATE_SIZES = [236, 1000, 5000, 10000]

# ---------------- Exact P1 benchmark term lists (same as before) ----------------
CATEGORY_A = [
    "phosphodiesterase", "dehydrogenase", "immunodeficiency",
    "glucuronidase", "aminotransferase", "acetyltransferase",
    "phosphatidylethanolamine", "hydroxymethylglutaryl",
    "cyclophosphamide", "dexamethasone", "methylprednisolone",
    "carboxypeptidase", "acetylcholinesterase", "phosphofructokinase",
    "immunoglobulin", "cardiomyopathy", "atherosclerosis",
    "glomerulonephritis", "encephalopathy", "thrombocytopenia",
]
CATEGORY_B = [
    "beta-adrenergic", "alpha-fetoprotein", "gamma-aminobutyric",
    "beta-galactosidase", "beta-lactamase", "alpha-tocopherol",
    "dose-dependent", "double-blind", "placebo-controlled",
    "receptor-mediated", "cell-mediated", "single-stranded",
    "double-stranded", "enzyme-linked", "membrane-bound",
    "dose-response", "cross-reactivity", "antigen-specific",
    "amino-terminal", "cell-surface",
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
    "polymerase chain reaction", "central nervous system",
    "acute myocardial infarction", "magnetic resonance imaging",
    "systemic lupus erythematosus", "polyacrylamide gel electrophoresis",
    "enzyme-linked immunosorbent assay", "randomized controlled trial",
    "blood brain barrier", "tumor necrosis factor",
    "epidermal growth factor", "coronary artery disease",
    "congestive heart failure", "squamous cell carcinoma",
    "cerebrospinal fluid", "peripheral blood mononuclear cells",
    "bone marrow transplantation", "computed tomography scan",
    "in situ hybridization", "high performance liquid chromatography",
]


def train_via_subprocess(n_terms: int) -> bool:
    """Runs train_one_tokenizer.py as an isolated subprocess. Returns
    True on success. Streams output live so you can watch progress."""
    print(f"\nLaunching subprocess for size={n_terms}...")
    t0 = time.time()
    proc = subprocess.Popen(
        [sys.executable, str(TRAIN_SCRIPT), str(n_terms)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    for line in proc.stdout:
        print(f"  [size={n_terms}] {line}", end="", flush=True)
    proc.wait()
    elapsed = time.time() - t0
    success = (proc.returncode == 0)
    print(f"  Subprocess for size={n_terms} {'SUCCEEDED' if success else 'FAILED'} "
          f"in {elapsed/60:.1f} min")
    return success


def measure_fertility(sp, sample_lines: int) -> float:
    total_tokens, total_words = 0, 0
    with open(CORPUS_PATH, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= sample_lines:
                break
            words = line.split()
            total_words += len(words)
            total_tokens += len(sp.encode(line, out_type=str))
    return total_tokens / total_words if total_words else 0.0


def evaluate_categories(sp):
    def tokens_in_context(term):
        sentence = f"The {term} was measured in this study."
        pieces = sp.encode(sentence, out_type=str)
        prefix_pieces = len(sp.encode("The ", out_type=str))
        suffix_pieces = len(sp.encode(" was measured in this study.", out_type=str))
        return max(len(pieces) - prefix_pieces - suffix_pieces + 1, 1)

    results = {}
    for cat_name, terms in [("A", CATEGORY_A), ("B", CATEGORY_B),
                             ("C", CATEGORY_C), ("D", CATEGORY_D)]:
        counts = [tokens_in_context(t) for t in terms]
        if cat_name != "D":
            pct_le2 = sum(1 for c in counts if c <= 2) / len(counts) * 100
            results[cat_name] = {"pct_le2_tokens": pct_le2, "avg_tokens": sum(counts) / len(counts)}
        else:
            results[cat_name] = {"avg_tokens": sum(counts) / len(counts)}
    return results


# ---------------- Run the sweep ----------------
print("=" * 70)
print("P2 INJECTION SIZE SWEEP (Jupyter-safe, subprocess-isolated)")
print("=" * 70)
print(f"Candidate sizes: {CANDIDATE_SIZES}")

sweep_results = []

for n in CANDIDATE_SIZES:
    print(f"\n{'='*70}")
    print(f"SIZE = {n}")
    print("=" * 70)

    success = train_via_subprocess(n)
    if not success:
        print(f"  SKIPPING evaluation for size={n} -- training failed.")
        sweep_results.append({"injection_size": n, "status": "FAILED"})
        continue

    model_path = str(OUTPUT_DIR / f"tokenizer_{n}" / "tokenizer.model")
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)

    print("  Measuring fertility (sample)...")
    fertility = measure_fertility(sp, FERTILITY_SAMPLE_LINES)

    print("  Evaluating Category A-D...")
    cats = evaluate_categories(sp)

    row = {
        "injection_size": n, "status": "OK",
        "fertility_sample": fertility,
        "cat_A_pct_le2": cats["A"]["pct_le2_tokens"],
        "cat_B_pct_le2": cats["B"]["pct_le2_tokens"],
        "cat_C_pct_le2": cats["C"]["pct_le2_tokens"],
        "cat_D_avg_tokens": cats["D"]["avg_tokens"],
    }
    sweep_results.append(row)
    print(f"  Fertility={fertility:.4f}  CatA={cats['A']['pct_le2_tokens']:.0f}%  "
          f"CatB={cats['B']['pct_le2_tokens']:.0f}%  CatC={cats['C']['pct_le2_tokens']:.0f}%  "
          f"CatD_avg={cats['D']['avg_tokens']:.2f}")

    del sp  # release before next iteration

print("\n" + "=" * 70)
print("SWEEP SUMMARY")
print("=" * 70)
sweep_df = pd.DataFrame(sweep_results)
print(sweep_df.to_string(index=False))
sweep_df.to_csv(OUTPUT_DIR / "sweep_results.csv", index=False)
print(f"\nSaved: {OUTPUT_DIR / 'sweep_results.csv'}")

print("\nP1 REFERENCE: Fertility=1.3151 (full corpus) | CatA=100% | CatB=100% | "
      "CatC=100% | CatD_avg=2.0")
