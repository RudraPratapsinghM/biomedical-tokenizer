# =============================================================================
# P2 vs BioGPT on the 2,000 injected terms themselves  (single Colab cell)
#
# Part 1 - each injected term on its own: how many pieces does P2 need,
#          how many does BioGPT need (and a 0-injection tokenizer, if found)?
# Part 2 - weighted by real usage: how often do these terms actually occur in
#          held-out text, and what share of BioGPT's total tokens would they
#          save? (This is the honest "does it matter in practice" number.)
#
# Runtime: standard CPU is fine. ~5-15 min, mostly BioGPT tokenizing Part 2.
# Edit the PATHS block if your Drive folders differ. Missing optional files
# are skipped with a message, never a crash.
# =============================================================================

!pip -q install sentencepiece sacremoses transformers

import re, os, csv, json, time, random
from collections import Counter
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")

# ----------------------------------------------------------------- PATHS
BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
P2_MODEL = BASE / "P2_FINAL_tokenizer_with_wiki" / "tokenizer.model"      # required
HELDOUT  = BASE / "full_corpus_heldout.txt"                                 # for Part 2
# optional 0-injection tokenizers - first one that exists is used
ZERO_INJECTION_CANDIDATES = [
    BASE / "P2_VANILLA_tokenizer_with_wiki" / "tokenizer.model",
    BASE / "mixed_sample_models" / "tokenizer_0" / "tokenizer.model",
    BASE / "mixed_sample_models" / "tokenizer_0.model",
]
OUT_DIR = BASE / "injected_terms_vs_biogpt"
HELDOUT_SAMPLE_LINES = 20_000      # lines for Part 2 (raise for a tighter number)
SEED = 1337
# -----------------------------------------------------------------------

import sentencepiece as spm
from transformers import AutoTokenizer

OUT_DIR.mkdir(parents=True, exist_ok=True)
assert P2_MODEL.exists(), f"P2 tokenizer not found: {P2_MODEL}"

STRUCTURE_TOKENS = ["<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
                    "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>"]
STRUCT_RE = re.compile("|".join(re.escape(t) for t in STRUCTURE_TOKENS))
BOUNDARY = "▁"

# ---- read the injected terms straight from the model file (no protobuf package needed)
def _varint(b, i):
    r = s = 0
    while True:
        x = b[i]; i += 1
        r |= (x & 0x7F) << s
        if not x & 0x80:
            return r, i
        s += 7

def _fields(b):
    i, n = 0, len(b)
    while i < n:
        tag, i = _varint(b, i)
        f, wt = tag >> 3, tag & 7
        if wt == 0:   v, i = _varint(b, i)
        elif wt == 1: v, i = b[i:i+8], i + 8
        elif wt == 2:
            L, i = _varint(b, i); v, i = b[i:i+L], i + L
        elif wt == 5: v, i = b[i:i+4], i + 4
        else: raise ValueError(f"wire type {wt}")
        yield f, wt, v

def injected_pieces(model_path):
    data = Path(model_path).read_bytes()
    out = []
    for f, wt, v in _fields(data):
        if f != 1 or wt != 2:
            continue
        piece, ptype = None, 1
        for sf, swt, sv in _fields(v):
            if sf == 1 and swt == 2: piece = sv.decode("utf-8", "replace")
            elif sf == 3 and swt == 0: ptype = sv
        if piece is not None and ptype == 4 and piece not in STRUCTURE_TOKENS:   # 4 = USER_DEFINED
            out.append(piece)
    return out

sp = spm.SentencePieceProcessor(); sp.load(str(P2_MODEL))
pieces = injected_pieces(P2_MODEL)
terms = [p.replace(BOUNDARY, " ").strip() for p in pieces]
print(f"Injected terms found in the P2 model: {len(terms)} (expected 2,000)")
assert len(terms) > 0

def sp_count(proc, text):
    """Pieces for text, ignoring standalone boundary markers (the known counting bug)."""
    return len([p for p in proc.encode(text, out_type=str) if p != BOUNDARY])

zero_path = next((p for p in ZERO_INJECTION_CANDIDATES if p.exists()), None)
sp0 = None
if zero_path:
    sp0 = spm.SentencePieceProcessor(); sp0.load(str(zero_path))
    print(f"0-injection tokenizer: {zero_path}")
else:
    print("No 0-injection tokenizer found at the listed paths - that column is skipped.")

print("Loading BioGPT tokenizer...")
bio = AutoTokenizer.from_pretrained("microsoft/biogpt")
def bio_count(text):
    return len(bio.encode(text, add_special_tokens=False))

# ================================================================ PART 1
rows = []
for piece, term in zip(pieces, terms):
    rows.append({
        "term": term,
        "words": len(term.split()),
        "p2_pieces": sp_count(sp, term),
        "zero_inj_pieces": sp_count(sp0, term) if sp0 else "",
        "biogpt_pieces": bio_count(term),
        "biogpt_split": " | ".join(bio.tokenize(term)),
    })

def mean(xs): return sum(xs) / len(xs) if xs else float("nan")
def hist(xs):
    c = Counter(min(x, 5) for x in xs)
    return {("5+" if k == 5 else str(k)): c[k] for k in sorted(c)}

p2  = [r["p2_pieces"] for r in rows]
bg  = [r["biogpt_pieces"] for r in rows]
z0  = [r["zero_inj_pieces"] for r in rows] if sp0 else []

print("\n" + "=" * 72)
print("PART 1 - each injected term on its own")
print("=" * 72)
print(f"Terms: {len(rows)}")
print(f"P2 mean pieces/term     : {mean(p2):.3f}   distribution {hist(p2)}")
if sp0:
    print(f"0-injection mean        : {mean(z0):.3f}   distribution {hist(z0)}")
print(f"BioGPT mean pieces/term : {mean(bg):.3f}   distribution {hist(bg)}")
print(f"Reduction vs BioGPT     : {100*(1-mean(p2)/mean(bg)):.1f}% fewer pieces on these terms")
not_single = [r for r in rows if r["p2_pieces"] != 1]
print(f"Terms P2 does NOT keep as 1 piece: {len(not_single)}"
      + (f"  e.g. {[r['term'] for r in not_single[:5]]}" if not_single else ""))

print("\nBy term length (words):")
for k in sorted(set(r["words"] for r in rows)):
    sub = [r for r in rows if r["words"] == k]
    line = f"  {k}-word: n={len(sub):5d}  P2 {mean([r['p2_pieces'] for r in sub]):.2f}"
    if sp0: line += f"  0-inj {mean([r['zero_inj_pieces'] for r in sub]):.2f}"
    line += f"  BioGPT {mean([r['biogpt_pieces'] for r in sub]):.2f}"
    print(line)

rows_sorted = sorted(rows, key=lambda r: r["biogpt_pieces"] - r["p2_pieces"], reverse=True)
print("\nBiggest savings (BioGPT pieces -> P2 pieces):")
for r in rows_sorted[:15]:
    print(f"  {r['term'][:45]:45s} {r['biogpt_pieces']} -> {r['p2_pieces']}   [{r['biogpt_split']}]")
same = sum(1 for r in rows if r["biogpt_pieces"] <= r["p2_pieces"])
print(f"\nTerms where BioGPT is already as good as P2 (no saving): {same} of {len(rows)}")

# ================================================================ PART 2
part2 = None
if HELDOUT.exists():
    print("\n" + "=" * 72)
    print(f"PART 2 - how often these terms occur in held-out text ({HELDOUT_SAMPLE_LINES:,}-line sample)")
    print("=" * 72)
    rng = random.Random(SEED); sample = []; n_seen = 0
    with open(HELDOUT, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            n_seen += 1
            if len(sample) < HELDOUT_SAMPLE_LINES: sample.append(line)
            else:
                j = rng.randint(0, n_seen - 1)
                if j < HELDOUT_SAMPLE_LINES: sample[j] = line
    sample = [" ".join(STRUCT_RE.sub(" ", l).split()) for l in sample]   # strip markers - fair to both

    term_id = {sp.piece_to_id(p): i for i, p in enumerate(pieces)}
    occ = Counter(); p2_total = 0; bio_total = 0; words_total = 0
    t0 = time.time()
    for k, line in enumerate(sample, 1):
        ids = [i for i, s in zip(sp.encode(line), sp.encode(line, out_type=str)) if s != BOUNDARY]
        p2_total += len(ids)
        for i in ids:
            if i in term_id: occ[term_id[i]] += 1
        bio_total += bio_count(line)
        words_total += len(line.split())
        if k % 5000 == 0:
            print(f"  {k:,} lines ({time.time()-t0:.0f}s)")

    hits = sum(occ.values())
    saved = sum(c * (rows[i]["biogpt_pieces"] - rows[i]["p2_pieces"]) for i, c in occ.items())
    used = sum(1 for i in range(len(rows)) if occ[i] > 0)
    print(f"Lines: {len(sample):,}   words: {words_total:,}")
    print(f"Injected-term occurrences found: {hits:,}  ({1000*hits/words_total:.2f} per 1,000 words)")
    print(f"Distinct injected terms that occurred at least once: {used} of {len(rows)}")
    print(f"P2 total tokens    : {p2_total:,}   (fertility {p2_total/words_total:.4f})")
    print(f"BioGPT total tokens: {bio_total:,}   (fertility {bio_total/words_total:.4f})")
    print(f"BioGPT tokens these terms would cost beyond P2: {saved:,} "
          f"= {100*saved/bio_total:.2f}% of BioGPT's total tokens")
    print("  -> that % is how much of the overall fertility gap the injected terms explain.")
    print("\nMost frequent injected terms in this sample:")
    for i, c in occ.most_common(15):
        r = rows[i]
        print(f"  {r['term'][:40]:40s} x{c:6,}   BioGPT {r['biogpt_pieces']} -> P2 {r['p2_pieces']}")
    for i, r in enumerate(rows): r["heldout_occurrences"] = occ[i]
    part2 = {"lines": len(sample), "words": words_total, "occurrences": hits,
             "distinct_terms_seen": used, "p2_tokens": p2_total, "biogpt_tokens": bio_total,
             "p2_fertility_markers_stripped": p2_total / words_total,
             "biogpt_fertility_markers_stripped": bio_total / words_total,
             "biogpt_extra_tokens_from_terms": saved,
             "pct_of_biogpt_tokens": 100 * saved / bio_total}
else:
    print(f"\nHeld-out file not found ({HELDOUT}) - Part 2 skipped. Set HELDOUT to your held-out .txt.")

# ================================================================ SAVE
with open(OUT_DIR / "injected_terms_vs_biogpt.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
summary = {"p2_model": str(P2_MODEL), "zero_injection_model": str(zero_path) if zero_path else None,
           "n_terms": len(rows), "p2_mean": mean(p2), "biogpt_mean": mean(bg),
           "zero_injection_mean": mean(z0) if sp0 else None,
           "pct_fewer_pieces_vs_biogpt": 100 * (1 - mean(p2) / mean(bg)),
           "p2_hist": hist(p2), "biogpt_hist": hist(bg), "part2": part2}
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nSaved: {OUT_DIR/'injected_terms_vs_biogpt.csv'} and summary.json")
