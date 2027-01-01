"""
ML / P2.1.3 -- Domain-Specificity Scoring

Score = log10( (corpus_freq/total_corpus_tokens) / general_english_freq ),
general-English reference via wordfreq. Multi-word terms scored by their
LEAST ordinary component word (minimum general-English frequency among
components -- a phrase is only as "ordinary" as its least ordinary part).
Confirmed from source, repointed to the new corpus's survivor pool.

Usage:
    python ML_P2.1.3_domain_specificity.py
    pip install wordfreq
"""

import pandas as pd
import numpy as np
from pathlib import Path
from wordfreq import word_frequency

INPUT_TSV = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.2_survivors.tsv")
OUTPUT_TSV = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.3_scored.tsv")

FLOOR_FREQ = 1e-10  # assigned to words wordfreq has never seen at all

print("=" * 60)
print("ML / P2.1.3 -- Domain-Specificity Scoring")
print("=" * 60)
print("\nLoading P2.1.2 survivor table...")
df = pd.read_csv(
    INPUT_TSV, sep="\t",
    dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category"},
    keep_default_na=False, na_values=[],
)
df = df[df["term"].astype(str).str.strip() != ""].copy()
print(f"Loaded {len(df):,} candidates")

total_corpus_tokens = int(df[df["shape"] == "glued"].loc[
    df["term"].str.count(" ") == 0, "frequency"
].sum())
print(f"Approx total corpus tokens: {total_corpus_tokens:,}")


def get_component_words(term: str, shape: str):
    if shape == "reconstructed_hyphen":
        return term.split("-")
    if shape == "reconstructed_charge":
        return [term.rstrip("+")]
    return term.split(" ")


print("\nExtracting unique component words...")
all_words = set()
component_cache = {}
for term, shape in zip(df["term"], df["shape"]):
    comps = get_component_words(term, shape)
    component_cache[(term, shape)] = comps
    all_words.update(comps)
print(f"Unique component words: {len(all_words):,}")

print("Querying wordfreq for each unique word...")
word_freq_cache = {}
for i, w in enumerate(all_words):
    word_freq_cache[w] = word_frequency(w, "en")
    if (i + 1) % 200_000 == 0:
        print(f"  {i+1:,} / {len(all_words):,} words looked up")
n_unknown = sum(1 for v in word_freq_cache.values() if v == 0)
print(f"Done. {n_unknown:,} words unknown to wordfreq (will use floor).")

print("\nScoring domain-specificity for every candidate...")
# CHANGED from MIN to GEOMETRIC MEAN across component words. MIN meant one
# rare/unknown sub-word (a gene name, drug code, cell-line id) could single-
# handedly set an entire phrase's domain-specificity to maximum, even when
# every other word in the phrase was completely ordinary English ("and",
# "of", "expression", "case"). Found via: "il-10 and il-12p40" scored as
# maximally domain-specific purely because of "il-12p40", despite "and"
# alone having a general-English frequency of 0.0257 (very common). The
# geometric mean lets every component contribute, so ordinary connector
# words pull a phrase's score back toward normal instead of being ignored
# outright. Each component is floored individually (not the aggregate) so
# log() is always defined.
general_freqs = []
for term, shape in zip(df["term"], df["shape"]):
    comps = component_cache[(term, shape)]
    comp_freqs = [word_freq_cache.get(w, 0.0) for w in comps]
    comp_freqs = [f if f > 0 else FLOOR_FREQ for f in comp_freqs]
    log_mean = sum(np.log(f) for f in comp_freqs) / len(comp_freqs)
    general_freqs.append(float(np.exp(log_mean)))

p_corpus = df["frequency"].values / total_corpus_tokens
df["domain_specificity"] = np.log10(p_corpus / np.array(general_freqs))

df.to_csv(OUTPUT_TSV, sep="\t", index=False)
print(f"\nSaved: {OUTPUT_TSV}  ({OUTPUT_TSV.stat().st_size/1e6:.1f} MB)")

print("\n" + "=" * 60)
print("VALIDATION -- spot check")
print("=" * 60)
df_idx = df.set_index("term")
for t in ["the", "patients", "galactosidase", "beta-galactosidase", "cell"]:
    if t in df_idx.index:
        row = df_idx.loc[t]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        print(f"  {t:<25} domain_specificity={row['domain_specificity']:.3f}")
    else:
        print(f"  {t:<25} NOT in survivor table")
print("\nExpect: 'the' strongly negative, 'galactosidase'/'beta-galactosidase' strongly positive.")

print("\n" + "=" * 60)
print("VALIDATION -- the specific bug this fix addresses")
print("=" * 60)
for t in ["il-10 and il-12p40", "expression of kruppel-like factor",
          "case of purtscher-like retinopathy"]:
    if t in df_idx.index:
        row = df_idx.loc[t]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        print(f"  {t:<40} domain_specificity={row['domain_specificity']:.3f}")
    else:
        print(f"  {t:<40} NOT in this corpus's survivor table")
print("\nThese should now score noticeably LOWER than before the fix -- they are")
print("mostly ordinary words (and/of/case/expression) plus one rare identifier,")
print("not genuinely domain-specific phrases throughout.")
print("\nALL DONE -- P2.1.3_scored.tsv ready for ML/P2.1.4 (NPMI)")
