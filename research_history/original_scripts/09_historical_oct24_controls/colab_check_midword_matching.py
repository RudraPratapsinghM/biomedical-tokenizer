# =============================================================================
# Do the injected terms break OTHER words, and what is the REAL token count?
# (single Colab cell, CPU, ~5-10 min)
#
# SentencePiece matches a user_defined_symbol ANYWHERE in the text, even inside
# another word, and it does this during training too. So an injected "ovine"
# can turn "bovine" into  b + ovine,  "gating" can turn "investigating" into
# investi.. + gating. This cell measures how often that happens with the real
# P2 tokenizer, compared with the 0-injection tokenizer.
# =============================================================================

!pip -q install sentencepiece

import re, csv, json, random
from collections import Counter, defaultdict
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")

BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
P2_MODEL   = BASE / "P2_FINAL_tokenizer_with_wiki" / "tokenizer.model"
ZERO_MODEL = BASE / "mixed_sample_models" / "tokenizer_0" / "tokenizer.model"
HELDOUT    = BASE / "full_corpus_heldout.txt"
OUT_DIR    = BASE / "injected_terms_vs_biogpt"
SAMPLE_LINES = 20_000
SEED = 1337

import sentencepiece as spm
OUT_DIR.mkdir(parents=True, exist_ok=True)
for p in (P2_MODEL, ZERO_MODEL, HELDOUT):
    assert p.exists(), f"missing: {p}"

STRUCTURE_TOKENS = ["<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
                    "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>"]
STRUCT_RE = re.compile("|".join(re.escape(t) for t in STRUCTURE_TOKENS))
B = "▁"

def _varint(b, i):
    r = s = 0
    while True:
        x = b[i]; i += 1; r |= (x & 0x7F) << s
        if not x & 0x80: return r, i
        s += 7
def _fields(b):
    i = 0
    while i < len(b):
        tag, i = _varint(b, i); f, wt = tag >> 3, tag & 7
        if wt == 0: v, i = _varint(b, i)
        elif wt == 1: v, i = b[i:i+8], i + 8
        elif wt == 2: L, i = _varint(b, i); v, i = b[i:i+L], i + L
        elif wt == 5: v, i = b[i:i+4], i + 4
        else: raise ValueError(wt)
        yield f, wt, v
def injected_pieces(path):
    out = []
    for f, wt, v in _fields(Path(path).read_bytes()):
        if f != 1 or wt != 2: continue
        piece, ptype = None, 1
        for sf, swt, sv in _fields(v):
            if sf == 1 and swt == 2: piece = sv.decode("utf-8", "replace")
            elif sf == 3 and swt == 0: ptype = sv
        if piece is not None and ptype == 4 and piece not in STRUCTURE_TOKENS:
            out.append(piece)
    return out

sp  = spm.SentencePieceProcessor(); sp.load(str(P2_MODEL))
sp0 = spm.SentencePieceProcessor(); sp0.load(str(ZERO_MODEL))
pieces = injected_pieces(P2_MODEL)
injected = set(pieces)
single = {p for p in pieces if B not in p}
print(f"Injected terms: {len(pieces)}  (single-word: {len(single)}, multi-word: {len(pieces)-len(single)})")

def toks(proc, text):
    return [p for p in proc.encode(text, out_type=str) if p != B]

# ---- 1. quick look at common words
print("\n1) How common words are split (P2 vs 0-injection):")
for w in ["bovine", "substantial", "investigating", "proteolytic", "absorption", "translation",
          "translational", "epithelial", "morphological", "pharmacological", "infarction",
          "axonal", "navigating", "analytic", "postoperatively"]:
    print(f"   {w:16s} P2 {sp.encode(w, out_type=str)!s:40s} 0-inj {sp0.encode(w, out_type=str)}")

# ---- read held-out sample, markers stripped
rng = random.Random(SEED); sample = []; n = 0
with open(HELDOUT, encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line: continue
        n += 1
        if len(sample) < SAMPLE_LINES: sample.append(line)
        else:
            j = rng.randint(0, n - 1)
            if j < SAMPLE_LINES: sample[j] = line
sample = [" ".join(STRUCT_RE.sub(" ", l).split()) for l in sample]
wf = Counter(w for l in sample for w in l.split())
total_words = sum(wf.values())
print(f"\nSample: {len(sample):,} lines, {total_words:,} words, {len(wf):,} distinct words")

# ---- 2. each single-word term: as a whole word vs inside other words
inside = Counter(); hosts = defaultdict(Counter)
for w, c in wf.items():
    L = len(w); seen = set()
    for i in range(L):
        for j in range(i + 2, L + 1):
            s = w[i:j]
            if s != w and s in single and s not in seen:
                seen.add(s); inside[s] += c; hosts[s][w] += c
rows = []
for t in single:
    whole, ins = wf[t], inside[t]
    rows.append({"term": t, "as_whole_word": whole, "inside_other_words": ins,
                 "inside_share": ins / (whole + ins) if whole + ins else 0.0,
                 "top_host_words": "; ".join(f"{h} x{c}" for h, c in hosts[t].most_common(5))})
rows.sort(key=lambda r: r["inside_other_words"], reverse=True)
bad = [r for r in rows if r["inside_other_words"] > r["as_whole_word"]]
print("\n2) Single-word injected terms that occur more often INSIDE other words than on their own:")
print(f"   {len(bad)} of {len(single)} terms")
print(f"   occurrences inside other words: {sum(r['inside_other_words'] for r in rows):,}   "
      f"as whole words: {sum(r['as_whole_word'] for r in rows):,}")
print("   Worst 20:")
for r in rows[:20]:
    print(f"   {r['term']:18s} whole x{r['as_whole_word']:<6,} inside x{r['inside_other_words']:<7,} e.g. {r['top_host_words'][:70]}")

# ---- 3. words that P2 now splits but the 0-injection tokenizer keeps whole
hurt = Counter(); helped = Counter()
for w, c in wf.items():
    a, b0 = sp.encode(w, out_type=str), sp0.encode(w, out_type=str)
    if len(a) > len(b0) and any(p in injected for p in a) and w not in injected:
        hurt[w] = c
    elif len(a) < len(b0):
        helped[w] = c
hurt_occ, help_occ = sum(hurt.values()), sum(helped.values())
print("\n3) Word occurrences in the sample:")
print(f"   made WORSE by an injected term (P2 splits more than 0-injection): {hurt_occ:,} "
      f"= {100*hurt_occ/total_words:.2f}% of all words, {len(hurt):,} distinct words")
print(f"   made better (P2 needs fewer pieces than 0-injection):           {help_occ:,} "
      f"= {100*help_occ/total_words:.2f}% of all words, {len(helped):,} distinct words")
print("   Most frequent words made worse:")
for w, c in hurt.most_common(20):
    print(f"   {w:22s} x{c:<6,} P2 {sp.encode(w, out_type=str)}  vs 0-inj {sp0.encode(w, out_type=str)}")

# ---- 4. real sequence length: every token id the model actually sees
# The project's counting rule drops a standalone "▁" piece. But when an injected
# term starts a word, P2 really emits TWO ids ("▁" + term) and the model must
# process both. This counts it both ways on the same sample.
BIOGPT_TOKENS_SAME_SAMPLE = 5_543_418   # from the previous cell's Part 2 (same file, seed, size)
def count(proc):
    allp = lone = 0
    for l in sample:
        ps = proc.encode(l, out_type=str)
        allp += len(ps); lone += sum(1 for p in ps if p == B)
    return allp, lone
p2_all, p2_lone = count(sp)
z_all, z_lone = count(sp0)
print("\n4) Total tokens on the sample (markers stripped):")
print(f"   {'':34s}{'every id':>12s}{'lone ▁ dropped':>16s}{'lone ▁ ids':>12s}")
print(f"   {'P2 (with wiki)':34s}{p2_all:12,}{p2_all-p2_lone:16,}{p2_lone:12,}")
print(f"   {'0-injection':34s}{z_all:12,}{z_all-z_lone:16,}{z_lone:12,}")
print(f"   {'BioGPT (previous cell)':34s}{BIOGPT_TOKENS_SAME_SAMPLE:12,}")
print(f"   Fertility, every id:      P2 {p2_all/total_words:.4f}   0-inj {z_all/total_words:.4f}   "
      f"BioGPT {BIOGPT_TOKENS_SAME_SAMPLE/total_words:.4f}")
print(f"   Fertility, lone ▁ dropped: P2 {(p2_all-p2_lone)/total_words:.4f}   0-inj {(z_all-z_lone)/total_words:.4f}")
print("   (Check: the 'lone ▁ dropped' P2 number should match the previous cell's 1.1293.)")

# ---- save
with open(OUT_DIR / "midword_matching_by_term.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
with open(OUT_DIR / "words_made_worse.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f); wr.writerow(["word", "count", "p2_pieces", "zero_inj_pieces"])
    for w, c in hurt.most_common():
        wr.writerow([w, c, " ".join(sp.encode(w, out_type=str)), " ".join(sp0.encode(w, out_type=str))])
(OUT_DIR / "midword_summary.json").write_text(json.dumps({
    "sample_lines": len(sample), "words": total_words,
    "terms_mostly_inside_other_words": len(bad), "single_word_terms": len(single),
    "word_occurrences_made_worse": hurt_occ, "pct_words_made_worse": 100 * hurt_occ / total_words,
    "word_occurrences_made_better": help_occ, "pct_words_made_better": 100 * help_occ / total_words,
    "p2_tokens_every_id": p2_all, "p2_lone_boundary_ids": p2_lone,
    "zero_inj_tokens_every_id": z_all, "zero_inj_lone_boundary_ids": z_lone,
    "biogpt_tokens_same_sample": BIOGPT_TOKENS_SAME_SAMPLE,
}, indent=2))
print(f"\nSaved to {OUT_DIR}: midword_matching_by_term.csv, words_made_worse.csv, midword_summary.json")
