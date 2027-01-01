# =============================================================================
# STEP 3 - test the fixed recipe before any full-size build
#
# Findings from Step 2 (same 200,000-line sample, production settings):
#   * bare single-word injected terms -> vocab loses all "▁%", "▁/", "▁=" ...
#     pieces -> +3.5% tokens
#   * the 8 section markers on their own (as user_defined) -> +1.5% tokens
#   * anchoring ("▁term") fixes most of it, but injection still does not beat
#     no injection (fertility +0.2%, MeSH +1.2%)
#
# Fixed recipe tested here:
#   * section markers removed from the TRAINING text and registered as
#     control_symbols (reserved ids, never matched inside text). The project's
#     manual-split wrapper already inserts their ids, so encoding still works.
#   * injected terms anchored ("▁term") and limited to terms that can help.
#   * byte_fallback=True so ü, ö, &, ? no longer become <unk>.
#
# Reuses Step 2's training sample and its A_none tokenizer. ~8 min per build,
# 5 builds -> ~40 min. Resumable.
# =============================================================================
!pip -q install sentencepiece
import re, os, csv, json, time, random
from collections import Counter
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
import sentencepiece as spm

BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
S2 = BASE / "STEP2_trigger_builds"
TRAIN_RAW = S2 / "train_sample.txt"            # Step 2's 200,000-line sample (has markers)
A_NONE    = S2 / "A_none.model"                 # Step 2's no-injection tokenizer
P2        = BASE / "P2_FINAL_tokenizer_with_wiki" / "tokenizer.model"
HELDOUT   = BASE / "full_corpus_heldout.txt"
MESH      = BASE / "mesh_full_descriptors.tsv"
OUT = BASE / "STEP3_fixed_recipe"
EVAL_LINES, VOCAB, SEED = 5_000, 42_000, 1337
OUT.mkdir(parents=True, exist_ok=True)
for p in (TRAIN_RAW, A_NONE, P2, HELDOUT, MESH): assert p.exists(), f"missing {p} (run Step 2 first)"

B = "▁"
MARKERS = ["<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
           "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>"]
MARK_RE = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")
def strip(s): return " ".join(MARK_RE.sub(" ", s).split())

# ---- marker-free training text
train_clean = OUT / "train_sample_no_markers.txt"
if not train_clean.exists():
    with open(TRAIN_RAW, encoding="utf-8") as f, open(train_clean, "w", encoding="utf-8") as g:
        for l in f:
            s = strip(l)
            if s: g.write(s + "\n")
print("training text ready (markers removed)")

# ---- the 2,000 production terms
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
TERMS = []
for f, wt, v in _fields(P2.read_bytes()):
    if f != 1 or wt != 2: continue
    piece, ptype = None, 1
    for sf, swt, sv in _fields(v):
        if sf == 1 and swt == 2: piece = sv.decode("utf-8", "replace")
        elif sf == 3 and swt == 0: ptype = sv
    if piece and ptype == 4 and piece not in MARKERS: TERMS.append(piece)

# ---- choose the terms that can actually help
base = spm.SentencePieceProcessor(model_file=str(A_NONE))
wf = Counter()
with open(train_clean, encoding="utf-8") as f:
    for l in f: wf.update(l.split())
starts = Counter()                          # how often each term is the START of a longer word
single = [t for t in TERMS if B not in t]
sset = set(single); maxl = max(map(len, single))
for w, c in wf.items():
    for k in range(2, min(len(w) - 1, maxl) + 1):
        if w[:k] in sset: starts[w[:k]] += c
def junk(t): return bool(re.search(r"[()\[\]{},;:]|\s/\s|www\.|https?:", t.replace(B, " ")))
useful, reasons = [], Counter()
for t in TERMS:
    text = t.replace(B, " ")
    if junk(t): reasons["junk shape"] += 1; continue
    if len(base.encode(text)) <= 1: reasons["already 1 token without injection"] += 1; continue
    if B not in t and starts[t] > wf[t]: reasons["mostly the start of a longer word"] += 1; continue
    useful.append(t)
print(f"terms kept as useful: {len(useful)} of {len(TERMS)}")
for k, v in reasons.most_common(): print(f"   dropped - {k}: {v}")
(OUT / "useful_terms.txt").write_text("\n".join(x.replace(B, " ") for x in useful), encoding="utf-8")
multi = [t for t in TERMS if B in t and not junk(t)]

CONTROL = "<s>,</s>," + ",".join(MARKERS)
CONFIGS = {
    "I_markers_as_control":           ([], False),
    "J_I_plus_multiword_anchored":    ([B + t for t in multi], False),
    "K_I_plus_useful_anchored":       ([B + t for t in useful], False),
    "L_I_byte_fallback":              ([], True),
    "M_K_byte_fallback":              ([B + t for t in useful], True),
}

# ---- eval data
random.seed(SEED)
held = [l.strip() for l in open(HELDOUT, encoding="utf-8", errors="replace") if l.strip()]
held = [strip(l) for l in random.Random(SEED).sample(held, EVAL_LINES)]
words = sum(len(l.split()) for l in held)
mesh = []
with open(MESH, encoding="utf-8", errors="replace") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        t = (r.get("deinverted_variant") or r.get("original_term") or "").strip()
        if t: mesh.append(t)
mesh_lc = [m.lower() for m in mesh]
SYM = ["%", "/", ":", "=", ";", "+", "-", "<", "[", "]", '"', "±", ">"]

def wrapper_selftest(sp):
    doc = "<|title|> Bovine serum albumin <|abstract|> <|methods|> We measured 45 % ( n = 12 ) . <|endoftext|>"
    ids = []
    for ch in MARK_RE.split(doc):
        if not ch.strip(): continue
        ids += [sp.piece_to_id(ch)] if ch in MARKERS else sp.encode(ch)
    got = [sp.id_to_piece(i) for i in ids if sp.id_to_piece(i) in MARKERS]
    return got == ["<|title|>", "<|abstract|>", "<|methods|>", "<|endoftext|>"] and sp.unk_id() not in [sp.piece_to_id(m) for m in MARKERS]

def score(name, sp):
    enc = sp.encode(held, out_type=str)
    tokens = sum(len(x) for x in enc); lone = sum(x.count(B) for x in enc)
    unk = sum(1 for x in sp.encode(held) for i in x if i == sp.unk_id())
    sub = held[:2000]
    rt = 100 * sum(1 for l in sub if " ".join(sp.decode(sp.encode(l)).split()) == l) / len(sub)
    m = sum(len(x) for x in sp.encode(mesh)) / len(mesh)
    ml = sum(len(x) for x in sp.encode(mesh_lc)) / len(mesh)
    have = sum(1 for s in SYM if sp.piece_to_id(B + s) != sp.unk_id())
    return {"config": name, "fertility": tokens / words, "lone_per_100w": 100 * lone / words,
            "mesh_orig": m, "mesh_lower": ml, "sym_kept": f"{have}/13", "unk": unk,
            "roundtrip_pct": rt, "wrapper_ok": wrapper_selftest(sp)}

rows = [score("A_none (Step 2)", base)]
for name, (uds, bf) in CONFIGS.items():
    prefix = OUT / name
    if not Path(str(prefix) + ".model").exists():
        t = time.time()
        spm.SentencePieceTrainer.train(
            input=str(train_clean), model_prefix=str(prefix), model_type="unigram", vocab_size=VOCAB,
            character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,
            pad_piece="<pad>", unk_piece="<unk>", control_symbols=CONTROL,
            user_defined_symbols=uds, byte_fallback=bf, input_sentence_size=1_000_000,
            shuffle_input_sentence=True, num_threads=os.cpu_count() or 4,
            train_extremely_large_corpus=True, minloglevel=2)
        print(f"built {name} in {(time.time()-t)/60:.1f} min")
    rows.append(score(name, spm.SentencePieceProcessor(model_file=str(prefix) + ".model")))
    r = rows[-1]; print(f"  {name:30s} fert {r['fertility']:.4f}  MeSH {r['mesh_orig']:.3f}")

a = rows[0]
print("\n" + "=" * 118)
print(f"{'config':32s}{'fert':>8s}{'vs A':>8s}{'lone▁/100w':>11s}{'MeSH':>8s}{'vs A':>8s}{'MeSH lc':>9s}{'▁sym':>7s}{'<unk>':>7s}{'rt %':>7s}{'wrapper':>9s}")
for r in rows:
    print(f"{r['config']:32s}{r['fertility']:8.4f}{100*(r['fertility']/a['fertility']-1):+7.2f}%{r['lone_per_100w']:11.2f}"
          f"{r['mesh_orig']:8.3f}{100*(r['mesh_orig']/a['mesh_orig']-1):+7.2f}%{r['mesh_lower']:9.3f}{r['sym_kept']:>7s}"
          f"{r['unk']:7d}{r['roundtrip_pct']:7.1f}{str(r['wrapper_ok']):>9s}")
(OUT / "STEP3_results.json").write_text(json.dumps(rows, indent=2))
print(f"\nSaved {OUT/'STEP3_results.json'} and useful_terms.txt. Paste this output back to Claude.")
