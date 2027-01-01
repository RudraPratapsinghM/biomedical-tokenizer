"""
P2 — FINAL EVALUATION

Evaluates the 5 successfully trained tokenizers against the baseline
tokenizers, using P1's exact benchmark term lists.

Two important corrections vs the earlier evaluation script:

1. HELD-OUT FERTILITY. The previous version measured fertility on the
   same corpus the tokenizers were trained on -- inflating results and
   making comparison to P1's held-out number invalid. This uses a
   held-out slice (lines the tokenizers never saw) instead.

2. BASELINE COMPARISON. Adds sp_vanilla_42k (and any other available
   baselines) so results are contextualized against a real reference,
   not just against each other.

Category A-D counting filters out empty boundary-marker pieces, which
SentencePiece can insert before protected symbols -- these carry no
content and aren't real fragmentation.
"""

import sentencepiece as spm
import pandas as pd
from pathlib import Path

BASE = Path(r"D:\TRANSFER\P2")
SWEEP_DIR = BASE / "07_tokenizers" / "injection_sweep"
BASELINES_DIR = BASE / "00_inputs" / "baselines"
CORPUS_PATH = BASE / "00_inputs" / "corpus" / "corpus_moses_vanilla.txt"

HELDOUT_SKIP_LINES = 1_100_000   # skip past most of the corpus
HELDOUT_EVAL_LINES = 50_000      # then evaluate on this many

SIZES = [236, 1000, 5000, 10000, 15000]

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
    "DNA", "RNA", "mRNA", "tRNA", "ATP", "ADP", "AMP", "GTP",
    "NADPH", "NADH", "NAD", "CoA", "EDTA", "NaCl", "cAMP",
    "IL-6", "IL-2", "IL-1", "IL-4", "CD4", "CD8", "CD3", "CD45",
    "p53", "IGF-1", "AP-1", "P450", "LDL", "HDL", "CO2", "O2",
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


def measure_heldout_fertility(sp) -> float:
    total_tokens, total_words, n_eval = 0, 0, 0
    with open(CORPUS_PATH, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < HELDOUT_SKIP_LINES:
                continue
            if n_eval >= HELDOUT_EVAL_LINES:
                break
            words = line.split()
            if not words:
                continue
            total_words += len(words)
            total_tokens += len(sp.encode(line, out_type=str))
            n_eval += 1
    return total_tokens / total_words if total_words else 0.0


def real_piece_count(sp, term: str) -> int:
    sentence = f"The {term} was measured in this study."
    full = [p for p in sp.encode(sentence, out_type=str) if p != "\u2581"]
    pre = [p for p in sp.encode("The ", out_type=str) if p != "\u2581"]
    suf = [p for p in sp.encode(" was measured in this study.", out_type=str) if p != "\u2581"]
    return max(len(full) - len(pre) - len(suf), 1)


def evaluate(sp):
    out = {}
    for name, terms in [("A", CATEGORY_A), ("B", CATEGORY_B),
                        ("C", CATEGORY_C), ("D", CATEGORY_D)]:
        counts = [real_piece_count(sp, t) for t in terms]
        out[f"cat_{name}_pct_le2"] = sum(1 for c in counts if c <= 2) / len(counts) * 100
        out[f"cat_{name}_avg"] = sum(counts) / len(counts)
    return out


models = []
for size in SIZES:
    p = SWEEP_DIR / f"tokenizer_{size}" / "tokenizer.model"
    if p.exists():
        models.append((f"P2_inject_{size}", p))

for baseline_name in ["sp_vanilla_42k", "bpe_42k", "biogpt_42k", "tokenizer_42k_fullfreq"]:
    bdir = BASELINES_DIR / baseline_name
    if bdir.exists():
        found = list(bdir.glob("*.model"))
        if found:
            models.append((f"BASELINE_{baseline_name}", found[0]))

print("=" * 78)
print("P2 FINAL EVALUATION")
print("=" * 78)
print(f"Models to evaluate: {len(models)}")
for name, _ in models:
    print(f"  {name}")
print(f"\nHeld-out fertility: lines {HELDOUT_SKIP_LINES:,} to "
      f"{HELDOUT_SKIP_LINES + HELDOUT_EVAL_LINES:,}\n")

rows = []
for name, path in models:
    print(f"--- {name} ---")
    sp = spm.SentencePieceProcessor()
    sp.load(str(path))

    fert = measure_heldout_fertility(sp)
    cats = evaluate(sp)

    row = {"model": name, "vocab_size": sp.get_piece_size(),
           "heldout_fertility": round(fert, 4)}
    row.update({k: round(v, 2) for k, v in cats.items()})
    rows.append(row)

    print(f"  Held-out fertility : {fert:.4f}")
    print(f"  Cat A (long words) : {cats['cat_A_pct_le2']:.0f}% <=2 tok, avg {cats['cat_A_avg']:.2f}")
    print(f"  Cat B (hyphenated) : {cats['cat_B_pct_le2']:.0f}% <=2 tok, avg {cats['cat_B_avg']:.2f}")
    print(f"  Cat C (abbrevs)    : {cats['cat_C_pct_le2']:.0f}% <=2 tok, avg {cats['cat_C_avg']:.2f}")
    print(f"  Cat D (phrases)    : avg {cats['cat_D_avg']:.2f} tok\n")

    del sp

df = pd.DataFrame(rows)
print("=" * 78)
print("SUMMARY")
print("=" * 78)
display_cols = ["model", "heldout_fertility", "cat_A_pct_le2", "cat_B_pct_le2",
                "cat_C_pct_le2", "cat_D_avg"]
print(df[display_cols].to_string(index=False))

out_path = SWEEP_DIR / "FINAL_evaluation_heldout.csv"
df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

print("\n" + "=" * 78)
print("P1 PUBLISHED REFERENCE")
print("=" * 78)
print("  Fertility (held-out)     : 1.3168")
print("  Category B (hyphenated)  : 100%     |  BioGPT: 0%")
print("  Category D (phrases)     : 2.0 avg  |  BioGPT: 2.7-2.9")
print("\nNote: P1 used 236 hand-curated terms. The P2_inject_236 row is the")
print("direct like-for-like comparison; larger sizes show how the automated")
print("method scales beyond what hand-curation can practically reach.")
