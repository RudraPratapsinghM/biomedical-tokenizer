# =============================================================================
# STEP 4 - build the fixed full-size tokenizer  (single Colab cell, High-RAM,
# ~50-60 min). Recipe "L" from Step 3:
#   * NO injected terms (Step 3: injection did not beat no-injection)
#   * the 8 section markers removed from the training text and registered as
#     control_symbols (reserved ids that never match inside text; the manual-
#     split wrapper inserts them)
#   * byte_fallback=True (no <unk>: ü, ö, &, ? are kept as bytes)
#   * everything else identical to the production build (vocab 42,000,
#     unigram, coverage 0.9995, same PubMed + Wikipedia training sample)
# Output: tokenizer_ready/P2_v2_tokenizer/  (tokenizer.model, .vocab,
#         manual_encode_wrapper.py, build_info.json). Skips training if the
#         model already exists.
# =============================================================================
!pip -q install sentencepiece
import re, os, json, time
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
import sentencepiece as spm

BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
TRAIN_SRC = BASE / "corpus_train_sample_mixed_with_wiki.txt"   # same sample as P2_FINAL_tokenizer_with_wiki
OUT = BASE / "P2_v2_tokenizer"
OUT.mkdir(parents=True, exist_ok=True)
assert TRAIN_SRC.exists(), f"missing {TRAIN_SRC}"

MARKERS = ["<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
           "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>"]
MARK_RE = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")

# ---- 1. marker-free training text (local disk, faster than Drive)
train_txt = Path("/content/train_no_markers.txt")
if not train_txt.exists():
    n = 0
    with open(TRAIN_SRC, encoding="utf-8", errors="replace") as f, open(train_txt, "w", encoding="utf-8") as g:
        for l in f:
            s = " ".join(MARK_RE.sub(" ", l).split())
            if s: g.write(s + "\n"); n += 1
    print(f"training lines (markers removed): {n:,}")

# ---- 2. train
prefix = OUT / "tokenizer"
if not Path(str(prefix) + ".model").exists():
    t = time.time()
    spm.SentencePieceTrainer.train(
        input=str(train_txt), model_prefix=str(prefix), model_type="unigram", vocab_size=42_000,
        character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,
        pad_piece="<pad>", unk_piece="<unk>",
        control_symbols="<s>,</s>," + ",".join(MARKERS),
        byte_fallback=True,
        input_sentence_size=5_000_000, shuffle_input_sentence=True,
        num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True)
    print(f"trained in {(time.time()-t)/60:.1f} min")
else:
    print("model already exists - skipping training")
sp = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
print(f"vocab {sp.get_piece_size():,}")

# ---- 3. wrapper (same contract as before: split markers out, insert their ids)
WRAPPER = '''import re
MARKERS = %r
_RE = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")
def manual_encode(sp, text):
    """Encode text that may contain section markers. Markers become their own
    single reserved id; everything else is encoded normally. Never call
    sp.encode() directly on text that contains markers."""
    ids = []
    for chunk in _RE.split(text):
        if not chunk or not chunk.strip():
            continue
        if chunk in MARKERS:
            ids.append(sp.piece_to_id(chunk))
        else:
            ids.extend(sp.encode(chunk))
    return ids
def manual_decode(sp, ids):
    """Decode ids back to text, keeping markers visible (plain sp.decode drops
    control symbols)."""
    out, buf = [], []
    for i in ids:
        p = sp.id_to_piece(i)
        if p in MARKERS:
            if buf: out.append(sp.decode(buf)); buf = []
            out.append(p)
        else:
            buf.append(i)
    if buf: out.append(sp.decode(buf))
    return " ".join(out)
''' % (MARKERS,)
(OUT / "manual_encode_wrapper.py").write_text(WRAPPER, encoding="utf-8")
ns = {}; exec(WRAPPER, ns); manual_encode, manual_decode = ns["manual_encode"], ns["manual_decode"]

# ---- 4. self-tests
ok = True
print("\nSELF-TEST")
for m in MARKERS:
    i = sp.piece_to_id(m); good = i != sp.unk_id() and manual_encode(sp, m) == [i]
    ok &= good; print(f"  {m:16s} id={i:<6d} {'OK' if good else 'FAIL'}")
doc = ("<|translated|><|title|> Bovine serum albumin in Baden-Württemberg <|abstract|> <|methods|> "
       "We measured 45 % ( n = 12 ) , p < 0.05 ; Löffler & Smith ? <|endoftext|>")
ids = manual_encode(sp, doc)
seen = [sp.id_to_piece(i) for i in ids if sp.id_to_piece(i) in MARKERS]
exp = ["<|translated|>", "<|title|>", "<|abstract|>", "<|methods|>", "<|endoftext|>"]
t2 = seen == exp; ok &= t2; print(f"  markers stay atomic and in order: {'OK' if t2 else 'FAIL ' + str(seen)}")
t3 = sp.unk_id() not in ids; ok &= t3; print(f"  no <unk> (ü, ö, &, ? kept via byte fallback): {'OK' if t3 else 'FAIL'}")
dec = manual_decode(sp, ids)
t4 = all(x in dec for x in ["Württemberg", "Löffler", "&", "?", "45 %"]) and all(m in dec for m in exp)
ok &= t4; print(f"  round-trip keeps special characters and markers: {'OK' if t4 else 'FAIL'}\n    {dec}")
for s in ["▁%", "▁/", "▁=", "▁:", "▁;", "▁+", "▁<"]:
    if sp.piece_to_id(s) == sp.unk_id(): print(f"  note: {s} not in vocab")
print(f"\n{'ALL SELF-TESTS PASSED' if ok else 'A SELF-TEST FAILED - do not use this tokenizer yet'}")
(OUT / "build_info.json").write_text(json.dumps({
    "recipe": "L: no injected terms, markers as control_symbols (removed from training text), byte_fallback",
    "training_source": str(TRAIN_SRC), "vocab_size": sp.get_piece_size(), "self_tests_passed": bool(ok)}, indent=2))
print(f"Saved to {OUT}")
