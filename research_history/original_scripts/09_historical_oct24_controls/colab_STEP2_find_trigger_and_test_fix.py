# =============================================================================
# STEP 2 - which injected terms make the vocabulary lose "▁%", "▁/", "▁=" ...,
#          and does the planned fix (anchoring + cleaning) stop it?
#
# Builds 8 small tokenizers on the SAME 200,000-line sample of your training
# corpus with the SAME settings as production - only the injected list changes.
# Each is scored on 5,000 held-out lines (markers removed, every token counted)
# and on all MeSH terms.
#
# Colab: High-RAM runtime recommended. ~5 min per build -> ~40-50 min total.
# Resumable: finished builds are kept in OUT_DIR and skipped on re-run.
# =============================================================================
!pip -q install sentencepiece
import re, os, csv, json, time, random
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
import sentencepiece as spm

BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
TRAIN   = BASE / "corpus_train_sample_mixed.txt"     # same corpus tok_0 / floor200 were trained on
P2      = BASE / "P2_FINAL_tokenizer_with_wiki" / "tokenizer.model"   # to read the 2,000 terms
HELDOUT = BASE / "full_corpus_heldout.txt"
MESH    = BASE / "mesh_full_descriptors.tsv"
OUT_DIR = BASE / "STEP2_trigger_builds"
TRAIN_LINES, EVAL_LINES, VOCAB = 200_000, 5_000, 42_000
SEED = 1337
OUT_DIR.mkdir(parents=True, exist_ok=True)
for p in (TRAIN, P2, HELDOUT, MESH): assert p.exists(), f"missing {p}"

B = "▁"
MARKERS = ["<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
           "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>"]
MARK_RE = re.compile("|".join(re.escape(m) for m in MARKERS))

# ---- the 2,000 injected terms, read from the production model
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
print(f"Injected terms: {len(TERMS)}")
def junk(t):
    s = t.replace(B, " ")
    return bool(re.search(r"[()\[\]{},;:]|\s/\s|www\.|https?:", s))
single = [t for t in TERMS if B not in t]
multi  = [t for t in TERMS if B in t]
clean  = [t for t in TERMS if not junk(t)]
has_symbol = [t for t in TERMS if re.search(r"[^\w\s▁\-.]", t)]
print(f"single-word {len(single)}, multi-word {len(multi)}, no junk shape {len(clean)}, contain a symbol {len(has_symbol)}")

CONFIGS = {
    "A_none":                 [],
    "B_all_2000_as_built":    TERMS,
    "C_single_word_only":     single,
    "D_multi_word_only":      multi,
    "E_markers_only":         MARKERS,
    "F_terms_with_symbols":   has_symbol,
    "G_all_2000_anchored":    [B + t for t in TERMS],
    "H_clean_anchored":       [B + t for t in clean],
}

# ---- training sample (same seed every run) and eval sample
random.seed(SEED)
train_txt = OUT_DIR / "train_sample.txt"
if not train_txt.exists():
    lines = [l for l in open(TRAIN, encoding="utf-8", errors="replace") if l.strip()]
    train_txt.write_text("".join(random.sample(lines, min(TRAIN_LINES, len(lines)))), encoding="utf-8")
    del lines
held = [l.strip() for l in open(HELDOUT, encoding="utf-8", errors="replace") if l.strip()]
held = [" ".join(MARK_RE.sub(" ", l).split()) for l in random.Random(SEED).sample(held, EVAL_LINES)]
words = sum(len(l.split()) for l in held)
mesh = []
with open(MESH, encoding="utf-8", errors="replace") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        t = (r.get("deinverted_variant") or r.get("original_term") or "").strip()
        if t: mesh.append(t)

SYM = ["%", "/", ":", "=", ";", "+", "-", "<", "[", "]", '"', "±", ">"]
rows = []
for name, uds in CONFIGS.items():
    prefix = OUT_DIR / name
    if not Path(str(prefix) + ".model").exists():
        t = time.time()
        spm.SentencePieceTrainer.train(
            input=str(train_txt), model_prefix=str(prefix), model_type="unigram", vocab_size=VOCAB,
            character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,
            pad_piece="<pad>", unk_piece="<unk>", control_symbols="<s>,</s>",
            user_defined_symbols=uds, input_sentence_size=TRAIN_LINES, shuffle_input_sentence=True,
            num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True, minloglevel=2)
        print(f"built {name} in {(time.time()-t)/60:.1f} min")
    sp = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
    enc = sp.encode(held, out_type=str)
    tokens = sum(len(x) for x in enc); lone = sum(x.count(B) for x in enc)
    mesh_avg = sum(len(x) for x in sp.encode(mesh, out_type=str)) / len(mesh)
    have = [s for s in SYM if sp.piece_to_id(B + s) != sp.unk_id()]
    rows.append({"config": name, "injected": len(uds), "fertility_honest": tokens / words,
                 "lone_per_100_words": 100 * lone / words, "mesh_avg_honest": mesh_avg,
                 "ws_symbol_pieces_kept": f"{len(have)}/{len(SYM)}", "missing": " ".join(s for s in SYM if s not in have)})
    r = rows[-1]
    print(f"  {name:24s} fert {r['fertility_honest']:.4f}  lone▁/100w {r['lone_per_100_words']:.2f}  "
          f"MeSH {r['mesh_avg_honest']:.3f}  ▁symbol pieces {r['ws_symbol_pieces_kept']}  missing: {r['missing']}")

print("\n" + "=" * 100)
print(f"{'config':26s}{'#inj':>6s}{'fert':>9s}{'lone▁/100w':>12s}{'MeSH':>8s}{'▁sym kept':>11s}   missing")
for r in rows:
    print(f"{r['config']:26s}{r['injected']:6d}{r['fertility_honest']:9.4f}{r['lone_per_100_words']:12.2f}"
          f"{r['mesh_avg_honest']:8.3f}{r['ws_symbol_pieces_kept']:>11s}   {r['missing']}")
(OUT_DIR / "STEP2_results.json").write_text(json.dumps(rows, indent=2))
print(f"\nSaved {OUT_DIR/'STEP2_results.json'}. Paste this output back to Claude.")
