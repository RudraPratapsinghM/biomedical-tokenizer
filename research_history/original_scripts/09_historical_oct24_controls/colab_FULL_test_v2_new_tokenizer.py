# =============================================================================
# FULL IN-DEPTH TEST v2: NEW P2_v2 tokenizer vs BioGPT, the old P2 (and every other tokenizer
# we have), with every number shown under every counting rule the project has
# used, so it is clear where the old "1.12 vs 1.18" came from and what is true.
#
# ONE Colab cell. CPU runtime is fine. Full held-out file: roughly 30-50 min
# (BioGPT's tokenizer is the slow part). Set QUICK = True for a 20,000-line
# trial run (~5 min) first if you like.
#
# Sections
#   0  tokenizers found
#   1  held-out PubMed fertility under 3 counting rules + bytes/token + <unk>
#      + bootstrap confidence intervals
#   2  fresh 2026 PubMed corpus (if the file is on Drive)
#   3  MeSH (all 27,455 terms), lower-case and original case, both counting rules
#   4  P1's Category A / B / C / D lists + numeric/dosage strings
#   5  injected-term audit: junk shapes, terms found inside other words,
#      words made worse, lone "▁" tokens
#   6  round-trip (encode -> decode) and why mismatches happen
#   7  vocabulary usage
#   8  SCOREBOARD (plain-language verdicts) + everything saved to Drive
#
# COUNTING RULES (each number is labelled with one):
#   LEGACY  = how the project measured until now: markers like <|title|> left in
#             the text and counted as words, lone "▁" pieces dropped.
#   STRIP   = markers removed from the text first, lone "▁" still dropped.
#   HONEST  = markers removed, EVERY token id counted (what the model really sees).
# HONEST is the one to put in a paper.
# =============================================================================

!pip -q install sentencepiece sacremoses transformers

import re, os, csv, json, time, random, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from google.colab import drive
drive.mount("/content/drive")

# ----------------------------------------------------------------- SETTINGS
BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
SP_TOKENIZERS = {          # name -> path ; missing ones are skipped
    "P2_v2 (NEW, fixed)":        BASE / "P2_v2_tokenizer" / "tokenizer.model",
    "P2_with_wiki (old)":        BASE / "P2_FINAL_tokenizer_with_wiki" / "tokenizer.model",
    "P2_pre_wiki":               BASE / "P2_FINAL_tokenizer" / "tokenizer.model",
    "zero_injection (tok_0)":    BASE / "mixed_sample_models" / "tokenizer_0" / "tokenizer.model",
    "floor200_N2000 (sweep)":    BASE / "floor_grid_models" / "tokenizer_floor200_N2000" / "tokenizer.model",
    "vanilla_with_wiki":         BASE / "P2_VANILLA_tokenizer_with_wiki" / "tokenizer.model",
}
MAIN = "P2_v2 (NEW, fixed)"
OLD = "P2_with_wiki (old)"
ZERO = "zero_injection (tok_0)"
HF_TOKENIZERS = {
    "BioGPT":     "microsoft/biogpt",
    "PubMedBERT": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "SciBERT":    "allenai/scibert_scivocab_uncased",
}
HELDOUT    = BASE / "full_corpus_heldout.txt"
MESH       = BASE / "mesh_full_descriptors.tsv"
FRESH_2026 = BASE / "pubmed_2026_eval_sample.tsv"   # copy it to Drive to include section 2
OUT_DIR    = BASE / "FULL_TEST_RESULTS_v2"
QUICK = False              # True = 20,000-line trial run
SAMPLE_LINES = 20_000 if QUICK else None   # None = whole held-out file
BOOT = 1000
SEED = 1337
# --------------------------------------------------------------------------

import sentencepiece as spm
from transformers import AutoTokenizer
OUT_DIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()
def stamp(): return f"[{(time.time()-T0)/60:5.1f} min]"

B = "▁"
MARKERS = ["<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
           "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>"]
MARK_RE = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")
def strip_markers(s): return " ".join(MARK_RE.sub(" ", s).split())

# ======================================================== 0. TOKENIZERS
print("=" * 78); print("0) TOKENIZERS"); print("=" * 78)

class SPTok:
    def __init__(self, name, path):
        self.name, self.kind = name, "sp"
        self.sp = spm.SentencePieceProcessor(); self.sp.load(str(path))
        self.unk = self.sp.unk_id()
        self.marker_ids = {m: self.sp.piece_to_id(m) for m in MARKERS}
        self.has_markers = all(i != self.unk for i in self.marker_ids.values())
        self.vocab = self.sp.get_piece_size()
    def pieces(self, text):
        """Token pieces exactly as the model would receive them. Markers stay
        atomic if this tokenizer has them (manual split, the project's wrapper)."""
        if not self.has_markers:
            return self.sp.encode(text, out_type=str)
        out = []
        for chunk in MARK_RE.split(text):
            if not chunk: continue
            if chunk in self.marker_ids: out.append(chunk)
            elif chunk.strip(): out.extend(self.sp.encode(chunk, out_type=str))
        return out
    def pieces_batch(self, texts):
        if not self.has_markers or not any("<|" in t for t in texts):
            return self.sp.encode(list(texts), out_type=str)
        return [self.pieces(t) if "<|" in t else self.sp.encode(t, out_type=str) for t in texts]
    def is_unk(self, p): return self.sp.piece_to_id(p) == self.unk

class HFTok:
    def __init__(self, name, repo):
        self.name, self.kind = name, "hf"
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.unk_str = self.tok.unk_token
        self.vocab = len(self.tok)
        self.has_markers = False
    def pieces(self, text): return self.tok.tokenize(text)
    def pieces_batch(self, texts): return [self.tok.tokenize(t) for t in texts]
    def is_unk(self, p): return p == self.unk_str

TOKS = {}
for name, path in SP_TOKENIZERS.items():
    if path.exists():
        TOKS[name] = SPTok(name, path)
        print(f"  OK   {name:28s} vocab {TOKS[name].vocab:,}  markers as single tokens: {TOKS[name].has_markers}")
    else:
        print(f"  --   {name:28s} not found ({path}) - skipped")
for name, repo in HF_TOKENIZERS.items():
    try:
        TOKS[name] = HFTok(name, repo)
        print(f"  OK   {name:28s} vocab {TOKS[name].vocab:,}  ({repo})")
    except Exception as e:
        print(f"  --   {name:28s} could not load ({e}) - skipped")
assert MAIN in TOKS and "BioGPT" in TOKS, "Need at least the current P2 tokenizer and BioGPT."

def n_honest(ps): return len(ps)
def n_drop(ps):   return sum(1 for p in ps if p != B)
def lone(ps):     return sum(1 for p in ps if p == B)

# injected terms read from the P2 model file itself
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
        if piece is not None and ptype == 4 and piece not in MARKERS:
            out.append(piece)
    return out
INJ = injected_pieces(SP_TOKENIZERS[OLD])   # the old 2,000-term list, audited against the new tokenizer
INJ_SET = set(INJ)
print(f"\n  Old injected list (from {OLD}): {len(INJ):,} terms - P2_v2 injects none")

RESULTS = {"settings": {"quick": QUICK, "sample_lines": SAMPLE_LINES, "boot": BOOT, "seed": SEED}}

# ======================================================== 1. HELD-OUT FERTILITY
print("\n" + "=" * 78); print("1) HELD-OUT PUBMED FERTILITY"); print("=" * 78)
raw = []
with open(HELDOUT, encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if line: raw.append(line)
if SAMPLE_LINES and len(raw) > SAMPLE_LINES:
    raw = random.Random(SEED).sample(raw, SAMPLE_LINES)
clean = [strip_markers(l) for l in raw]
W_legacy = np.array([len(l.split()) for l in raw], dtype=np.int64)
W = np.array([len(l.split()) for l in clean], dtype=np.int64)
BYTES = np.array([len(l.encode("utf-8")) for l in clean], dtype=np.int64)
print(f"  {len(raw):,} lines | words incl. markers {W_legacy.sum():,} | words {W.sum():,} | "
      f"marker words {W_legacy.sum()-W.sum():,}")

PER_DOC = {}          # name -> honest token counts per line
USED_IDS = {}
UNK = {}
fert = {}
CH = 5000
for name, tk in TOKS.items():
    t = time.time()
    leg = np.zeros(len(raw), np.int64); st = np.zeros(len(raw), np.int64); hon = np.zeros(len(raw), np.int64)
    lone_total = 0; unk_total = 0; used = Counter() if tk.kind == "sp" else None
    for s in range(0, len(raw), CH):
        P_raw = tk.pieces_batch(raw[s:s+CH])
        P_cln = tk.pieces_batch(clean[s:s+CH])
        for k, (pr, pc) in enumerate(zip(P_raw, P_cln)):
            leg[s+k] = n_drop(pr) if tk.kind == "sp" else len(pr)
            st[s+k]  = n_drop(pc) if tk.kind == "sp" else len(pc)
            hon[s+k] = len(pc)
            lone_total += lone(pc) if tk.kind == "sp" else 0
            unk_total += sum(1 for p in pc if tk.is_unk(p))
            if used is not None: used.update(pc)
        if (s // CH) % 10 == 0:
            print(f"    {stamp()} {name}: {min(s+CH, len(raw)):,}/{len(raw):,}")
    PER_DOC[name] = hon; USED_IDS[name] = used; UNK[name] = unk_total
    fert[name] = {"LEGACY": leg.sum() / W_legacy.sum(), "STRIP": st.sum() / W.sum(),
                  "HONEST": hon.sum() / W.sum(), "bytes_per_token": BYTES.sum() / hon.sum(),
                  "tokens_honest": int(hon.sum()), "lone_boundary_tokens": int(lone_total),
                  "unk_tokens": int(unk_total)}
    print(f"  {stamp()} {name} done in {(time.time()-t)/60:.1f} min")

print(f"\n  {'tokenizer':28s}{'LEGACY':>9s}{'STRIP':>9s}{'HONEST':>9s}{'bytes/tok':>10s}{'lone ▁':>10s}{'<unk>':>8s}")
for name, r in fert.items():
    print(f"  {name:28s}{r['LEGACY']:9.4f}{r['STRIP']:9.4f}{r['HONEST']:9.4f}{r['bytes_per_token']:10.3f}"
          f"{r['lone_boundary_tokens']:10,}{r['unk_tokens']:8,}")

def boot_ratio_diff(a, b, w, iters=BOOT, seed=SEED):
    rng = np.random.default_rng(seed); n = len(w); d = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, n, n)
        ww = w[idx].sum(); d[i] = a[idx].sum() / ww - b[idx].sum() / ww
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def compare(a_name, b_name):
    a, b = PER_DOC[a_name], PER_DOC[b_name]
    fa, fb = a.sum() / W.sum(), b.sum() / W.sum()
    lo, hi = boot_ratio_diff(a, b, W)
    pct = 100 * (fa / fb - 1)
    return {"a": a_name, "b": b_name, "fert_a": fa, "fert_b": fb, "diff": fa - fb,
            "ci95": [lo, hi], "pct": pct, "significant": not (lo <= 0 <= hi)}

COMP = {}
for other in ["BioGPT", ZERO, OLD, "PubMedBERT", "SciBERT", "vanilla_with_wiki"]:
    if other in PER_DOC and other != MAIN:
        COMP[other] = compare(MAIN, other)
print(f"\n  HONEST fertility, {MAIN} vs others (negative = P2 needs fewer tokens):")
for k, c in COMP.items():
    print(f"   vs {k:24s} P2 {c['fert_a']:.4f} vs {c['fert_b']:.4f}  diff {c['diff']:+.4f} "
          f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]  = {c['pct']:+.2f}%  "
          f"{'significant' if c['significant'] else 'NOT significant'}")
RESULTS["heldout"] = {"lines": len(raw), "words": int(W.sum()), "fertility": fert, "comparisons": COMP}

# ======================================================== 2. FRESH 2026 CORPUS
print("\n" + "=" * 78); print("2) FRESH 2026 PUBMED CORPUS"); print("=" * 78)
if FRESH_2026.exists():
    docs = []
    with open(FRESH_2026, encoding="utf-8", errors="replace") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for r in rd:
            t = f"{(r.get('title_tok') or '').strip()} {(r.get('abstract_tok') or '').strip()}".strip()
            if t: docs.append(" ".join(t.split()))
    w2 = np.array([len(d.split()) for d in docs]); b2 = np.array([len(d.encode('utf-8')) for d in docs])
    fresh = {}
    for name, tk in TOKS.items():
        h = np.array([len(p) for p in tk.pieces_batch(docs)])
        fresh[name] = {"HONEST": h.sum() / w2.sum(), "bytes_per_token": b2.sum() / h.sum(), "per_doc": h}
        print(f"  {name:28s} HONEST fertility {fresh[name]['HONEST']:.4f}   bytes/token {fresh[name]['bytes_per_token']:.3f}")
    a, b = fresh[MAIN]["per_doc"], fresh["BioGPT"]["per_doc"]
    lo, hi = boot_ratio_diff(a, b, w2)
    pct = 100 * (fresh[MAIN]["HONEST"] / fresh["BioGPT"]["HONEST"] - 1)
    print(f"  P2 vs BioGPT on 2026 text: {pct:+.2f}%  diff CI [{lo:+.4f}, {hi:+.4f}]")
    RESULTS["fresh_2026"] = {"docs": len(docs), "words": int(w2.sum()),
                             "fertility": {k: {kk: vv for kk, vv in v.items() if kk != 'per_doc'} for k, v in fresh.items()},
                             "p2_vs_biogpt_pct": pct, "ci95_diff": [lo, hi]}
else:
    print(f"  Not found: {FRESH_2026} - copy pubmed_2026_eval_sample.tsv there to include this section.")

# ======================================================== 3. MeSH
print("\n" + "=" * 78); print("3) MeSH - all descriptor terms"); print("=" * 78)
mesh = []
with open(MESH, encoding="utf-8", errors="replace") as f:
    rd = csv.DictReader(f, delimiter="\t")
    for r in rd:
        t = (r.get("deinverted_variant") or r.get("original_term") or "").strip()
        if t: mesh.append(t)
print(f"  Loaded {len(mesh):,} MeSH terms (expected 27,455)")
MESH_RES = {}
mesh_rows = {}
for case in ["lowercase (legacy)", "original case"]:
    terms = [t.lower() for t in mesh] if case.startswith("lower") else mesh
    per = {}
    for name, tk in TOKS.items():
        P = tk.pieces_batch(terms)
        hon = np.array([len(p) for p in P]); drp = np.array([n_drop(p) if tk.kind == "sp" else len(p) for p in P])
        per[name] = (hon, drp)
        if case == "original case": mesh_rows[name] = hon
    print(f"\n  [{case}]  {'tokenizer':28s}{'HONEST':>9s}{'lone▁ dropped':>15s}{'% 1 token':>11s}")
    MESH_RES[case] = {}
    for name, (hon, drp) in per.items():
        MESH_RES[case][name] = {"HONEST": float(hon.mean()), "lone_dropped": float(drp.mean()),
                                "pct_single": float(100 * (hon == 1).mean())}
        print(f"  {'':22s}{name:28s}{hon.mean():9.3f}{drp.mean():15.3f}{100*(hon==1).mean():10.1f}%")
    for other in ["BioGPT", ZERO, OLD]:
        if other in per:
            a, b = per[MAIN][0].astype(float), per[other][0].astype(float)
            rng = np.random.default_rng(SEED); n = len(a); d = np.empty(BOOT)
            for i in range(BOOT):
                idx = rng.integers(0, n, n); d[i] = a[idx].mean() - b[idx].mean()
            lo, hi = np.percentile(d, [2.5, 97.5])
            pct = 100 * (a.mean() / b.mean() - 1)
            better = int((a < b).sum()); worse = int((a > b).sum())
            print(f"   HONEST P2 vs {other}: {a.mean():.3f} vs {b.mean():.3f}  ({pct:+.2f}%)  CI [{lo:+.3f}, {hi:+.3f}]  "
                  f"terms better {better:,} / worse {worse:,} / same {n-better-worse:,}")
            MESH_RES[case][f"P2_vs_{other}"] = {"pct": pct, "ci95": [float(lo), float(hi)],
                                                "terms_better": better, "terms_worse": worse}
RESULTS["mesh"] = MESH_RES

# ======================================================== 4. P1 CATEGORY LISTS
print("\n" + "=" * 78); print("4) P1's CATEGORY LISTS + numeric/dosage strings (HONEST pieces per item)"); print("=" * 78)
CATS = {
 "A long single words": ["phosphodiesterase", "dehydrogenase", "immunodeficiency", "glucuronidase", "aminotransferase",
   "acetyltransferase", "phosphatidylethanolamine", "hydroxymethylglutaryl", "cyclophosphamide", "dexamethasone",
   "methylprednisolone", "carboxypeptidase", "acetylcholinesterase", "phosphofructokinase", "immunoglobulin",
   "cardiomyopathy", "atherosclerosis", "glomerulonephritis", "encephalopathy", "thrombocytopenia"],
 "B hyphenated (Moses form)": ["beta - adrenergic", "alpha - fetoprotein", "gamma - aminobutyric", "beta - galactosidase",
   "beta - lactamase", "alpha - tocopherol", "dose - dependent", "double - blind", "placebo - controlled",
   "receptor - mediated", "cell - mediated", "single - stranded", "double - stranded", "enzyme - linked",
   "membrane - bound", "dose - response", "cross - reactivity", "antigen - specific", "amino - terminal", "cell - surface"],
 "B hyphenated (raw form)": ["beta-adrenergic", "alpha-fetoprotein", "gamma-aminobutyric", "beta-galactosidase",
   "beta-lactamase", "dose-dependent", "double-blind", "placebo-controlled", "receptor-mediated", "single-stranded"],
 "C abbreviations": ["DNA", "RNA", "mRNA", "tRNA", "ATP", "ADP", "AMP", "GTP", "NADPH", "NADH", "NAD", "CoA", "EDTA",
   "NaCl", "cAMP", "IL-6", "IL-2", "IL-1", "IL-4", "CD4", "CD8", "CD3", "CD45", "p53", "IGF-1", "AP-1", "P450",
   "LDL", "HDL", "CO2", "O2"],
 "D multi-word phrases": ["polymerase chain reaction", "central nervous system", "acute myocardial infarction",
   "magnetic resonance imaging", "systemic lupus erythematosus", "polyacrylamide gel electrophoresis",
   "enzyme - linked immunosorbent assay", "randomized controlled trial", "blood brain barrier", "tumor necrosis factor",
   "epidermal growth factor", "coronary artery disease", "congestive heart failure", "squamous cell carcinoma",
   "cerebrospinal fluid", "bone marrow transplantation", "computed tomography scan", "in situ hybridization",
   "high performance liquid chromatography", "peripheral blood mononuclear cells"],
 "numeric / dosage": ["5mg/kg", "200mcg", "2.5mg", "10mg/day", "500mg twice daily", "0.9% NaCl", "150mEq/L",
   "1.5 mL", "IV 20mg/hr", "40 units/mL", "q.i.d.", "b.i.d.", "100,000 IU", "3.2 g/dL"],
}
cat_rows = []; CAT_RES = {}
for cat, items in CATS.items():
    CAT_RES[cat] = {}
    for variant in ["as written", "lowercase"]:
        its = items if variant == "as written" else [i.lower() for i in items]
        line = f"  {cat:26s} {variant:10s}"
        for name, tk in TOKS.items():
            P = tk.pieces_batch(its)
            h = [len(p) for p in P]
            CAT_RES[cat][f"{name} | {variant}"] = sum(h) / len(h)
            for it, p in zip(its, P):
                cat_rows.append([cat, variant, it, name, len(p), n_drop(p) if tk.kind == "sp" else len(p), " ".join(p)])
            line += f" {name.split(' ')[0][:10]:>10s} {sum(h)/len(h):5.2f}"
        print(line)
print("  (Old Category D numbers for reference, LEGACY counting: control 3.150, the wrong-list 6,000 build 2.200.)")
RESULTS["categories"] = CAT_RES

# ======================================================== 5. INJECTED-TERM AUDIT
print("\n" + "=" * 78); print("5) INJECTED-TERM AUDIT"); print("=" * 78)
terms_txt = [p.replace(B, " ").strip() for p in INJ]
bio = TOKS["BioGPT"]
bio_n = [len(p) for p in bio.pieces_batch(terms_txt)]
zero_n = [len(p) for p in TOKS[ZERO].pieces_batch(terms_txt)] if ZERO in TOKS else [None] * len(INJ)
p2_n = [len(p) for p in TOKS[MAIN].pieces_batch(terms_txt)]
def shape_flags(t):
    f = []
    if re.search(r"[()\[\]{}]", t): f.append("bracket")
    if re.search(r"[,;:]|\s/\s", t): f.append("punctuation , ; : /")
    if re.search(r"www\.|https?:|\.(org|com|net|gov|edu|uk|ac)\b", t): f.append("url")
    if len(t.split()) >= 4: f.append("4+ words")
    if re.fullmatch(r"[\d\W_]+", t): f.append("digits/punct only")
    return f
wf = Counter(w for l in clean for w in l.split())
inside_start = Counter(); inside_mid = Counter(); hosts = defaultdict(Counter)
single = {p for p in INJ if B not in p}
MAXL = max((len(p) for p in single), default=0)
for w, c in wf.items():
    L = len(w); seen = set()
    for i in range(L):
        for j in range(i + 2, min(L, i + MAXL) + 1):
            s = w[i:j]
            if s != w and s in single and s not in seen:
                seen.add(s); hosts[s][w] += c
                (inside_start if i == 0 else inside_mid)[s] += c
audit = []
for p, t, b_, z_, q_ in zip(INJ, terms_txt, bio_n, zero_n, p2_n):
    whole = wf[p] if p in single else None
    ins_s, ins_m = inside_start[p], inside_mid[p]
    fl = shape_flags(t)
    if p in single and (ins_s + ins_m) > (whole or 0): fl.append("mostly inside other words")
    audit.append({"term": t, "words": len(t.split()), "p2_pieces": q_, "zero_inj_pieces": z_, "biogpt_pieces": b_,
                  "as_whole_word": whole if whole is not None else "", "inside_at_word_start": ins_s if p in single else "",
                  "inside_mid_word": ins_m if p in single else "", "flags": "; ".join(fl),
                  "top_hosts": "; ".join(f"{h} x{c}" for h, c in hosts[p].most_common(4))})
n = len(audit)
flag_count = Counter(f for a in audit for f in a["flags"].split("; ") if f)
already = sum(1 for a in audit if a["biogpt_pieces"] <= 1)
already0 = sum(1 for a in audit if a["zero_inj_pieces"] == 1)
print(f"  Terms: {n:,}")
print(f"  BioGPT already keeps as 1 token: {already:,} ({100*already/max(n,1):.1f}%)   0-injection already 1 token: {already0:,}")
print(f"  Shape / behaviour flags:")
for k, v in flag_count.most_common():
    print(f"    {k:28s} {v:5,}")
clean_terms = sum(1 for a in audit if not a["flags"])
print(f"  Terms with no flag at all: {clean_terms:,} of {n:,}")
print("  Examples by flag:")
for k in flag_count:
    ex = [a["term"] for a in audit if k in a["flags"]][:6]
    print(f"    {k:28s} {ex}")
# words made worse vs 0-injection (HONEST pieces)
hurt = Counter(); helped = Counter()
if ZERO in TOKS:
    vocab_words = list(wf)
    Pm = TOKS[MAIN].pieces_batch(vocab_words); Pz = TOKS[ZERO].pieces_batch(vocab_words)
    for w, a, z in zip(vocab_words, Pm, Pz):
        if len(a) > len(z) and any(x in INJ_SET for x in a) and w not in INJ_SET: hurt[w] = wf[w]
        elif len(a) < len(z): helped[w] = wf[w]
    tw = sum(wf.values())
    print(f"\n  Word occurrences made WORSE by an injected term (vs 0-injection): {sum(hurt.values()):,} "
          f"({100*sum(hurt.values())/tw:.2f}% of words, {len(hurt):,} distinct words)")
    print(f"  Word occurrences made BETTER (fewer pieces than 0-injection):     {sum(helped.values()):,} "
          f"({100*sum(helped.values())/tw:.2f}% of words, {len(helped):,} distinct words)")
    print("  Most frequent words made worse:")
    for w, c in hurt.most_common(25):
        print(f"    {w:24s} x{c:<7,} P2 {TOKS[MAIN].pieces(w)}   0-inj {TOKS[ZERO].pieces(w)}")
RESULTS["injected_audit"] = {"terms": n, "biogpt_already_single": already, "zero_inj_already_single": already0,
    "flags": dict(flag_count), "no_flag": clean_terms,
    "word_occ_made_worse": int(sum(hurt.values())), "word_occ_made_better": int(sum(helped.values())),
    "lone_boundary_tokens_heldout": fert[MAIN]["lone_boundary_tokens"]}

# ======================================================== 6. ROUND-TRIP
print("\n" + "=" * 78); print("6) ROUND-TRIP encode -> decode (P2, first 20,000 lines, markers removed)"); print("=" * 78)
sp_main = TOKS[MAIN].sp
rt = clean[:20000]; exact = nfkc_only = 0; other = []
for l in rt:
    d = " ".join(sp_main.decode(sp_main.encode(l)).split())
    if d == l: exact += 1
    elif d == " ".join(unicodedata.normalize("NFKC", l).split()): nfkc_only += 1
    else: other.append((l, d))
print(f"  exact: {100*exact/len(rt):.2f}%   differs only by Unicode NFKC normalisation: {100*nfkc_only/len(rt):.2f}%   "
      f"other differences: {100*len(other)/len(rt):.2f}%")
def first_diff(a, b):
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return a[max(0, i-25):i+25], b[max(0, i-25):i+25]
for a, d in other[:8]:
    x, y = first_diff(a, d); print(f"    original: ...{x}...\n    decoded : ...{y}...")
RESULTS["round_trip"] = {"lines": len(rt), "exact_pct": 100 * exact / len(rt),
                         "nfkc_only_pct": 100 * nfkc_only / len(rt), "other_pct": 100 * len(other) / len(rt)}

# ======================================================== 7. VOCAB USAGE
print("\n" + "=" * 78); print("7) VOCABULARY USAGE on the held-out text"); print("=" * 78)
VOC = {}
for name, tk in TOKS.items():
    if tk.kind != "sp": continue
    used = USED_IDS[name]
    vocab_pieces = [tk.sp.id_to_piece(i) for i in range(tk.vocab)]
    never = [p for p in vocab_pieces if used[p] == 0]
    inj_never = sum(1 for p in INJ if used[p] == 0) if name == MAIN else None
    VOC[name] = {"vocab": tk.vocab, "never_used": len(never), "pct_never_used": 100 * len(never) / tk.vocab}
    msg = f"  {name:28s} never used: {len(never):6,} of {tk.vocab:,} ({100*len(never)/tk.vocab:.2f}%)"
    if inj_never is not None: msg += f"   injected terms never matched: {inj_never:,} of {len(INJ):,}"; VOC[name]["injected_never_matched"] = inj_never
    print(msg)
RESULTS["vocab_usage"] = VOC

# ======================================================== 8. SCOREBOARD
print("\n" + "=" * 78); print("8) SCOREBOARD - plain language"); print("=" * 78)
fb = fert["BioGPT"]; fm = fert[MAIN]
print(f"  Where the old '1.12 vs 1.18' came from (held-out PubMed, {MAIN} vs BioGPT):")
for rule in ["LEGACY", "STRIP", "HONEST"]:
    print(f"    {rule:7s} P2 {fm[rule]:.4f}  BioGPT {fb[rule]:.4f}  -> P2 {100*(fm[rule]/fb[rule]-1):+.2f}%")
c = COMP["BioGPT"]
v1 = "P2 needs FEWER tokens than BioGPT" if c["diff"] < 0 else "P2 needs MORE tokens than BioGPT"
print(f"\n  FERTILITY (HONEST): {v1}: {c['pct']:+.2f}%  ({'statistically significant' if c['significant'] else 'not significant'})")
if ZERO in COMP:
    z = COMP[ZERO]
    print(f"  P2_v2 vs the old no-injection tokenizer tok_0 (HONEST): {z['pct']:+.2f}% "
          f"({'significant' if z['significant'] else 'not significant'})")
    if OLD in COMP:
        o = COMP[OLD]
        print(f"  P2_v2 vs the OLD P2 tokenizer (HONEST): {o['pct']:+.2f}% "
              f"({'significant' if o['significant'] else 'not significant'}) - negative means the fix helped")
m = MESH_RES["original case"].get("P2_vs_BioGPT"); ml = MESH_RES["lowercase (legacy)"].get("P2_vs_BioGPT")
if m:  print(f"  MeSH (HONEST, original case): P2 vs BioGPT {m['pct']:+.2f}%  CI {['%+.3f' % x for x in m['ci95']]}")
if ml: print(f"  MeSH (HONEST, lowercase):     P2 vs BioGPT {ml['pct']:+.2f}%  CI {['%+.3f' % x for x in ml['ci95']]}")
mz = MESH_RES["original case"].get(f"P2_vs_{ZERO}")
if mz: print(f"  MeSH, P2_v2 vs tok_0 (original case): {mz['pct']:+.2f}%")
dkey = [k for k in CAT_RES["D multi-word phrases"] if k.startswith(MAIN) and "lowercase" in k]
bkey = [k for k in CAT_RES["D multi-word phrases"] if k.startswith("BioGPT") and "lowercase" in k]
if dkey and bkey:
    pd_, bd_ = CAT_RES["D multi-word phrases"][dkey[0]], CAT_RES["D multi-word phrases"][bkey[0]]
    print(f"  Category D (lowercase, HONEST): P2 {pd_:.2f} vs BioGPT {bd_:.2f} pieces/phrase ({100*(pd_/bd_-1):+.1f}%)")
ia = RESULTS["injected_audit"]
print(f"  Injected list: {ia['biogpt_already_single']:,} of {ia['terms']:,} already single tokens in BioGPT; "
      f"{ia['terms']-ia['no_flag']:,} carry a warning flag; words made worse {ia['word_occ_made_worse']:,} "
      f"vs made better {ia['word_occ_made_better']:,}")
print(f"  Lone '▁' tokens P2 adds on held-out text: {fm['lone_boundary_tokens']:,} "
      f"({100*fm['lone_boundary_tokens']/W.sum():.2f} per 100 words)")
print(f"  Round-trip exact {RESULTS['round_trip']['exact_pct']:.1f}%, NFKC-only {RESULTS['round_trip']['nfkc_only_pct']:.1f}%, "
      f"other {RESULTS['round_trip']['other_pct']:.1f}%")

# ---- save
def jdefault(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)
(OUT_DIR / "FULL_TEST_summary.json").write_text(json.dumps(RESULTS, indent=2, default=jdefault))
with open(OUT_DIR / "injected_terms_audit.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(audit[0].keys())); wr.writeheader(); wr.writerows(audit)
with open(OUT_DIR / "category_items.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f); wr.writerow(["category", "variant", "item", "tokenizer", "pieces_honest", "pieces_lone_dropped", "pieces"])
    wr.writerows(cat_rows)
if hurt:
    with open(OUT_DIR / "words_made_worse.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["word", "count", "p2_pieces", "zero_inj_pieces"])
        for w, c_ in hurt.most_common():
            wr.writerow([w, c_, " ".join(TOKS[MAIN].pieces(w)), " ".join(TOKS[ZERO].pieces(w))])
with open(OUT_DIR / "mesh_per_term.csv", "w", newline="", encoding="utf-8") as f:
    names = list(mesh_rows); wr = csv.writer(f); wr.writerow(["term"] + names)
    for i, t in enumerate(mesh): wr.writerow([t] + [int(mesh_rows[nm][i]) for nm in names])
print(f"\n{stamp()} DONE. Everything saved in {OUT_DIR}")
print("Paste this whole output back to Claude.")
