# =============================================================================
# STEP 5 - last fair test of injection: up to 500 MULTI-WORD medical terms
#          that the tokenizer would otherwise break apart.
#
# Selection (decided before running):
#   1. candidates = multi-word terms (2-4 words) from the EBM-ranked pool with
#      pool frequency >= 200 (the same floor as the production list)
#   2. drop junk shapes (brackets, commas, ; :  " / ", URLs)
#   3. keep only terms that occur >= MIN_FREQ times in the training sample
#      (exact phrase, counted directly - rare terms cannot move anything)
#   4. keep only terms the no-injection tokenizer (recipe L) splits into >= 2 pieces
#   5. rank two ways:  A) by EBM importance score   B) by tokens saved
#      (frequency x (pieces - 1)) among the top half by EBM score
#   6. build N = 100 / 250 / 500 for each ranking -> 6 tokenizers
# Every build = recipe L (markers as control symbols, byte_fallback) + the terms
# injected ANCHORED ("▁w1▁w2"), same 200,000-line sample as Steps 2-3.
#
# PASS RULE (fixed now): a build is adopted only if, against L,
#   fertility improves by >= 0.10%  AND  MeSH (original case) is not worse.
#
# Needs: Step 3 done (reuses its sample and L model) + the EBM-ranked pool on
# Drive. ~8 min per build -> ~50 min. Resumable.
# =============================================================================
!pip -q install sentencepiece
import re, os, csv, json, time, random
from collections import Counter
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
import sentencepiece as spm

BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
S3 = BASE / "STEP3_fixed_recipe"
TRAIN   = S3 / "train_sample_no_markers.txt"
L_MODEL = S3 / "L_I_byte_fallback.model"
POOL    = BASE / "P2_ML_ranked_pool.tsv"   # copy from D:\TRANSFER\P2\ML\output\ to Drive
HELDOUT = BASE / "full_corpus_heldout.txt"
MESH    = BASE / "mesh_full_descriptors.tsv"
OUT = BASE / "STEP5_multiword_injection"
TERM_COL = SCORE_COL = FREQ_COL = None   # leave None to auto-detect; set if auto-detect fails
POOL_MIN_FREQ = 200             # frequency floor in the pool (same floor=200 as the chosen production list)
MAX_CANDIDATES = 30_000         # then the top multi-word candidates by EBM score
MIN_FREQ = 30                   # exact occurrences in the 200k-line training sample (~1/6 of the pool's corpus)
SIZES = [100, 250, 500]
EVAL_LINES, VOCAB, SEED = 5_000, 42_000, 1337
OUT.mkdir(parents=True, exist_ok=True)
for p in (TRAIN, L_MODEL, POOL, HELDOUT, MESH): assert p.exists(), f"missing {p}"

B = "\u2581"
MARKERS = ["<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
           "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>"]
MARK_RE = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")
def strip(s): return " ".join(MARK_RE.sub(" ", s).split())
def junk(t): return bool(re.search(r"[()\[\]{},;:]|\s/\s|www\.|https?:|\s-\s", t))

# ---- 1. read the EBM pool (only multi-word rows kept in memory)
with open(POOL, encoding="utf-8", errors="replace") as f:
    header = f.readline().rstrip("\n").split("\t")
print("pool columns:", header)
low = [h.lower() for h in header]
tcol = header.index(TERM_COL) if TERM_COL else next(
    (i for i, h in enumerate(low) if h in ("term", "candidate", "ngram", "phrase", "text")), None)
scol = header.index(SCORE_COL) if SCORE_COL else next(
    (i for i, h in enumerate(low) if "ebm" in h or "pred" in h), None)
if scol is None:
    scol = next((i for i, h in enumerate(low) if "score" in h), None)
fcol = header.index(FREQ_COL) if FREQ_COL else next((i for i, h in enumerate(low) if h in ("frequency", "freq", "count")), None)
assert tcol is not None and scol is not None and fcol is not None, "Set TERM_COL, SCORE_COL and FREQ_COL at the top."
print(f"using term '{header[tcol]}', score '{header[scol]}', frequency '{header[fcol]}' (floor {POOL_MIN_FREQ})")
cands = []
with open(POOL, encoding="utf-8", errors="replace") as f:
    f.readline()
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) <= max(tcol, scol, fcol): continue
        t = " ".join(parts[tcol].split())
        n = len(t.split())
        if 2 <= n <= 4 and not junk(t):
            try:
                if float(parts[fcol]) >= POOL_MIN_FREQ: cands.append((float(parts[scol]), t))
            except ValueError: pass
cands.sort(reverse=True)
seen = set(); top = []
for s, t in cands:
    if t not in seen: seen.add(t); top.append((s, t))
    if len(top) >= MAX_CANDIDATES: break
del cands
print(f"multi-word candidates with pool frequency >= {POOL_MIN_FREQ}, top by EBM: {len(top):,}")

# ---- 2. exact phrase frequency in the training sample (case as written in pool,
#         plus the sentence-start capitalised form, counted separately)
forms = {}
for s, t in top:
    forms[t] = (s, t)
    cap = t[0].upper() + t[1:]
    if cap != t: forms[cap] = (s, t)
freq = Counter()
lens = sorted({len(f.split()) for f in forms})
t0 = time.time()
with open(TRAIN, encoding="utf-8") as fh:
    for k, line in enumerate(fh):
        w = line.split()
        for n in lens:
            for i in range(len(w) - n + 1):
                g = " ".join(w[i:i+n])
                if g in forms: freq[g] += 1
        if k % 50000 == 0 and k: print(f"  counted {k:,} lines ({time.time()-t0:.0f}s)")
base = spm.SentencePieceProcessor(model_file=str(L_MODEL))
rows = []
for f_, (s, t) in forms.items():
    c = freq[f_]
    if c < MIN_FREQ: continue
    pieces = len(base.encode(f_))
    if pieces < 2: continue
    rows.append({"form": f_, "term": t, "ebm": s, "freq": c, "pieces_without": pieces, "saved": c * (pieces - 1)})
print(f"forms passing frequency >= {MIN_FREQ} in the sample and split by the base tokenizer: {len(rows):,}")
if not rows: raise SystemExit('No eligible terms - lower POOL_MIN_FREQ / MIN_FREQ.')
print(f"  sizes that can be built: {[n for n in SIZES if n <= len(rows)]}")
with open(OUT / "eligible_terms.tsv", "w", newline="", encoding="utf-8") as g:
    wr = csv.DictWriter(g, fieldnames=list(rows[0].keys()), delimiter="\t"); wr.writeheader()
    wr.writerows(sorted(rows, key=lambda r: -r["ebm"]))

by_ebm = [r["form"] for r in sorted(rows, key=lambda r: -r["ebm"])]
cut = sorted(r["ebm"] for r in rows)[len(rows) // 2] if rows else 0
by_saved = [r["form"] for r in sorted([r for r in rows if r["ebm"] >= cut], key=lambda r: -r["saved"])]
CONFIGS = {}
for n in SIZES:
    if len(by_ebm) >= n:   CONFIGS[f"EBM_top{n}"]   = by_ebm[:n]
    if len(by_saved) >= n: CONFIGS[f"SAVED_top{n}"] = by_saved[:n]
for k, v in CONFIGS.items():
    (OUT / f"{k}_terms.txt").write_text("\n".join(v), encoding="utf-8")
    print(f"  {k:14s} {len(v)} terms, e.g. {v[:6]}")

# ---- 3. eval data (same as Step 3)
held = [l.strip() for l in open(HELDOUT, encoding="utf-8", errors="replace") if l.strip()]
held = [strip(l) for l in random.Random(SEED).sample(held, EVAL_LINES)]
words = sum(len(l.split()) for l in held)
mesh = []
with open(MESH, encoding="utf-8", errors="replace") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        t = (r.get("deinverted_variant") or r.get("original_term") or "").strip()
        if t: mesh.append(t)
CAT_D = ["polymerase chain reaction", "central nervous system", "acute myocardial infarction",
   "magnetic resonance imaging", "systemic lupus erythematosus", "polyacrylamide gel electrophoresis",
   "enzyme - linked immunosorbent assay", "randomized controlled trial", "blood brain barrier", "tumor necrosis factor",
   "epidermal growth factor", "coronary artery disease", "congestive heart failure", "squamous cell carcinoma",
   "cerebrospinal fluid", "bone marrow transplantation", "computed tomography scan", "in situ hybridization",
   "high performance liquid chromatography", "peripheral blood mononuclear cells"]
SYM = ["%", "/", ":", "=", ";", "+", "-", "<", "[", "]", '"', "±", ">"]

def score(name, sp, injected=()):
    enc = sp.encode(held, out_type=str)
    tokens = sum(len(x) for x in enc); lone = sum(x.count(B) for x in enc)
    inj = set(B + t.replace(" ", B) for t in injected)
    hits = sum(1 for x in enc for p in x if p in inj)
    return {"config": name, "n": len(injected), "fertility": tokens / words, "lone_per_100w": 100 * lone / words,
            "mesh": sum(len(x) for x in sp.encode(mesh)) / len(mesh),
            "mesh_lower": sum(len(x) for x in sp.encode([m.lower() for m in mesh])) / len(mesh),
            "cat_d": sum(len(x) for x in sp.encode(CAT_D)) / len(CAT_D),
            "sym_kept": sum(1 for s in SYM if sp.piece_to_id(B + s) != sp.unk_id()),
            "term_hits_per_1000w": 1000 * hits / words}

results = [score("L (no injection)", base)]
CONTROL = "<s>,</s>," + ",".join(MARKERS)
for name, terms in CONFIGS.items():
    prefix = OUT / name
    if not Path(str(prefix) + ".model").exists():
        t = time.time()
        spm.SentencePieceTrainer.train(
            input=str(TRAIN), model_prefix=str(prefix), model_type="unigram", vocab_size=VOCAB,
            character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,
            pad_piece="<pad>", unk_piece="<unk>", control_symbols=CONTROL,
            user_defined_symbols=[B + x.replace(" ", B) for x in terms], byte_fallback=True,
            input_sentence_size=1_000_000, shuffle_input_sentence=True,
            num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True, minloglevel=2)
        print(f"built {name} in {(time.time()-t)/60:.1f} min")
    results.append(score(name, spm.SentencePieceProcessor(model_file=str(prefix) + ".model"), terms))
    r = results[-1]; print(f"  {name:14s} fert {r['fertility']:.4f}  MeSH {r['mesh']:.3f}")

L = results[0]
print("\n" + "=" * 120)
print(f"{'config':18s}{'#':>5s}{'fert':>9s}{'vs L':>8s}{'MeSH':>8s}{'vs L':>8s}{'MeSH lc':>9s}{'CatD':>7s}{'lone▁':>7s}{'▁sym':>6s}{'hits/1kw':>10s}  PASS?")
for r in results:
    df = 100 * (r["fertility"] / L["fertility"] - 1); dm = 100 * (r["mesh"] / L["mesh"] - 1)
    ok = (r is not L) and df <= -0.10 and dm <= 0.0
    r["fert_vs_L_pct"], r["mesh_vs_L_pct"], r["pass"] = df, dm, ok
    print(f"{r['config']:18s}{r['n']:5d}{r['fertility']:9.4f}{df:+7.2f}%{r['mesh']:8.3f}{dm:+7.2f}%{r['mesh_lower']:9.3f}"
          f"{r['cat_d']:7.2f}{r['lone_per_100w']:7.2f}{r['sym_kept']:4d}/13{r['term_hits_per_1000w']:10.2f}  "
          f"{'' if r is L else ('PASS' if ok else 'no')}")
(OUT / "STEP5_results.json").write_text(json.dumps(results, indent=2))
print(f"\nPASS rule: fertility at least 0.10% better than L AND MeSH not worse.")
print(f"Saved in {OUT} (results, eligible_terms.tsv, each config's term list). Paste this output back to Claude.")
