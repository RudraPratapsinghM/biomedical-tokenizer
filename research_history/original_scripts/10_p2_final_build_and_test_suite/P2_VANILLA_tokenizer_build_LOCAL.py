"""
P2_VANILLA_tokenizer_build_LOCAL.py -- local-machine version of
P2_VANILLA_tokenizer_build.py, for when Colab compute/quota is unavailable.

Training itself needs no GPU -- SentencePiece training is CPU+RAM only --
so this runs fine on the local Windows machine. The only real risk on
32GB RAM is input_sentence_size=5_000_000, but that parameter already
CAPS how many sentences SentencePiece loads for training regardless of
how big the full corpus file is, so memory use should be comparable to
what the Colab run used, not driven by total corpus size.

Same exact parameters as the Colab version (and as the confirmed
production training cell) -- only the paths changed, from Google Drive
to local disk. If training still runs out of memory locally, lower
input_sentence_size (e.g. to 2_000_000) and note that in the output,
since that's a real parameter change and would need to match on the
production/vanilla pair to stay a clean comparison.

All three input paths below are confirmed local files -- corpus and
heldout from the project's own file layout, and MeSH confirmed present
at the path it was downloaded to. These numbers are the real thing, not
a proxy.

Run with:
    python P2_VANILLA_tokenizer_build_LOCAL.py
"""

import os
import time
from pathlib import Path

try:
    import sentencepiece as spm
except ImportError:
    raise SystemExit(
        "sentencepiece not installed locally. Run:\n"
        "    pip install sentencepiece\n"
        "then re-run this script."
    )

# --- Confirmed local paths ---
MIXED_SAMPLE = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_train_sample_mixed_with_wiki.txt")
FULL_HELDOUT = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_heldout_true.txt")
MESH_PATH = Path(r"D:\TRANSFER\P2\00_inputs\baselines\mesh_full_descriptors.tsv")  # full 27,455-term file

# Output goes in the local ML folder, parallel to the existing production
# tokenizers already recorded there (P2_FINAL_tokenizer / P2_FINAL_tokenizer_with_wiki).
OUT_DIR = Path(r"D:\TRANSFER\P2\ML\P2_VANILLA_tokenizer_with_wiki")
OUT_DIR.mkdir(parents=True, exist_ok=True)

assert MIXED_SAMPLE.exists(), (
    f"Not found: {MIXED_SAMPLE}\n"
    "This is the confirmed local corpus path -- if it's missing, check "
    "whether BUILD_mixed_training_sample.py's output ever got moved."
)
for p, label in ((FULL_HELDOUT, "heldout"), (MESH_PATH, "MeSH")):
    if not p.exists():
        print(f"WARNING: {label} file not found at {p} -- the validation "
              f"section below will be skipped for it. Training will still proceed.")

STRUCTURE_TOKENS = [
    "<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
    "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>",
]
assert len(STRUCTURE_TOKENS) == 8
print(f"Structure tokens ({len(STRUCTURE_TOKENS)}): {STRUCTURE_TOKENS}")
print("Injected medical terms: 0 (deliberately -- this is the vanilla/control tokenizer)")

model_prefix = str(OUT_DIR / "tokenizer")
model_path = Path(model_prefix + ".model")

user_defined = STRUCTURE_TOKENS  # the only line that differs from production
print(f"Total user_defined_symbols: {len(user_defined)} (8 structure + 0 terms)")

if model_path.exists():
    print(f"Model already exists at {model_path} -- skipping training. Delete it first to retrain.")
else:
    print("=" * 70)
    print("Training the vanilla (non-injected) baseline tokenizer -- LOCAL")
    print("=" * 70)
    t0 = time.time()
    spm.SentencePieceTrainer.train(
        input=str(MIXED_SAMPLE),
        model_prefix=model_prefix,
        model_type="unigram",
        vocab_size=42_000,
        character_coverage=0.9995,
        pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,
        pad_piece="<pad>", unk_piece="<unk>",
        control_symbols="<s>,</s>",
        user_defined_symbols=user_defined,
        input_sentence_size=5_000_000,
        shuffle_input_sentence=True,
        num_threads=os.cpu_count() or 4,
        train_extremely_large_corpus=True,
    )
    print(f"SUCCESS in {(time.time()-t0)/60:.1f} min")

sp = spm.SentencePieceProcessor()
sp.load(str(model_path))
print(f"\nLoaded. Vocab size: {sp.get_piece_size():,}")
for tok in STRUCTURE_TOKENS:
    tid = sp.piece_to_id(tok)
    status = "OK" if tid != sp.unk_id() else "MISSING -- PROBLEM"
    print(f"  {tok:<16} id={tid}  {status}")

# ---------------------------------------------------------------------------
# Same manual-split wrapper as production.
# ---------------------------------------------------------------------------
import re

_STRUCT_RE = re.compile("(" + "|".join(re.escape(t) for t in STRUCTURE_TOKENS) + ")")
_STRUCT_SET = set(STRUCTURE_TOKENS)


def manual_encode(sp, text: str):
    ids = []
    for piece in _STRUCT_RE.split(text):
        if not piece:
            continue
        if piece in _STRUCT_SET:
            ids.append(sp.piece_to_id(piece))
        else:
            ids.extend(sp.encode(piece, out_type=int))
    return ids


def manual_decode(sp, ids):
    return sp.decode(ids)


print("\n" + "=" * 70)
print("SELF-TEST -- same checks as the production build")
print("=" * 70)

test_passed = True

print("\nTest 1 -- each structure token encodes to exactly its own single ID")
for tok in STRUCTURE_TOKENS:
    ids = manual_encode(sp, tok)
    expected = [sp.piece_to_id(tok)]
    ok = ids == expected
    test_passed &= ok
    print(f"  {tok:<16} -> {ids}  {'OK' if ok else f'FAIL (expected {expected})'}")

print("\nTest 2 -- realistic mixed document, structure tokens stay atomic")
sample_doc = (
    "<|title|> beta-galactosidase activity in patients with cirrhosis "
    "<|abstract|> <|background|> Liver disease remains a major cause of morbidity . "
    "<|methods|> We measured beta-galactosidase activity in 42 patients . "
    "<|results|> Activity was significantly elevated ( p < 0.05 ) . "
    "<|conclusions|> These findings support further investigation .<|endoftext|>"
)
ids = manual_encode(sp, sample_doc)
pieces = [sp.id_to_piece(i) for i in ids]
found_tokens = [p for p in pieces if p in _STRUCT_SET]
expected_order = ["<|title|>", "<|abstract|>", "<|background|>", "<|methods|>",
                  "<|results|>", "<|conclusions|>", "<|endoftext|>"]
ok2 = found_tokens == expected_order
test_passed &= ok2
print(f"  Found: {found_tokens}")
print(f"  {'OK' if ok2 else 'FAIL'}")

print("\n" + "=" * 70)
print("ALL SELF-TESTS PASSED" if test_passed else "SELF-TEST FAILURE -- DO NOT use this tokenizer")
print("=" * 70)
assert test_passed, "Self-test failed -- see output above."

# ---------------------------------------------------------------------------
# Fertility / MeSH check -- using the real, confirmed local files.
# ---------------------------------------------------------------------------
BOUNDARY_PIECE = "\u2581"


def content_pieces_plain(text):
    pieces = sp.encode(text, out_type=str)
    return [p for p in pieces if p != BOUNDARY_PIECE]


def fertility_on(corpus_path):
    total_tokens, total_words = 0, 0
    with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            words = line.split()
            if not words:
                continue
            total_words += len(words)
            total_tokens += len(content_pieces_plain(line))
    return total_tokens / total_words if total_words else 0


if FULL_HELDOUT.exists():
    fert = fertility_on(FULL_HELDOUT)
    print(f"\nVanilla tokenizer fertility (on {FULL_HELDOUT.name}): {fert:.4f}")
    print("Production (P2_FINAL_tokenizer_with_wiki) fertility: 1.1253")
else:
    print(f"\nSkipped fertility check -- {FULL_HELDOUT} not found.")

if MESH_PATH.exists():
    import pandas as pd
    mesh_df = pd.read_csv(MESH_PATH, sep="\t")
    col = "deinverted_variant" if "deinverted_variant" in mesh_df.columns else None
    natural_terms = [
        (getattr(row, "deinverted_variant", None) or getattr(row, "original_term", None))
        for row in mesh_df.itertuples()
    ] if col else mesh_df.iloc[:, 0].astype(str).tolist()
    mesh_terms_lower = [str(t).lower() for t in natural_terms if t]
    mesh_counts = [len(content_pieces_plain(t)) for t in mesh_terms_lower]
    mesh_avg = sum(mesh_counts) / len(mesh_counts) if mesh_counts else 0
    print(f"Vanilla tokenizer MeSH avg pieces (on {MESH_PATH.name}, "
          f"{len(mesh_terms_lower):,} terms): {mesh_avg:.3f}")
    print("Production (P2_FINAL_tokenizer_with_wiki) MeSH avg pieces: 3.123")
    print("A worse (higher) number here is expected -- no protected terms in this")
    print("tokenizer. That gap is exactly what Model B vs Model C is meant to isolate.")
else:
    print(f"Skipped MeSH check -- {MESH_PATH} not found. Expected it there from an "
          f"earlier Drive download -- re-check the path if this fires.")

print(f"\nSaved tokenizer to: {OUT_DIR}")
print("These fertility/MeSH numbers are the real, comparable ones for the")
print("Model B vs Model C writeup -- same files used to validate production.")
