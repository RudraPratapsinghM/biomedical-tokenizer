"""
CONTROL EXPERIMENT v2 -- match sp_vanilla_42k's ACTUAL training method.

FINDING SO FAR: CONTROL v1 (word-frequency TSV, zero injected terms) landed
at 1.3868 -- nearly identical to P2_inject_236 (1.3867) and far from
sp_vanilla_42k (1.2390). That already rules out injected terms as the cause.

Digging into the P1 chats turned up why. sp_vanilla_42k was NEVER trained on
a word-frequency TSV. It was trained directly on raw corpus TEXT (actual
sentences, sampled + shuffled). The TSV method was a workaround P1 adopted
LATER, for P1's own warm-start tokenizer (yours_42k) only, specifically to
dodge an out-of-memory crash when training on P1's original 42GB full corpus
on local hardware.

So the "clean ablation" P1's paper describes -- "identical algorithm,
identical corpus... but no warm start" -- was never actually clean.
yours_42k and sp_vanilla_42k differ in how the UNDERLYING MODEL was fit
(word-frequency TSV vs raw sentences with real context), not only in
whether a warm start was applied. Feeding SentencePiece one isolated word
per line removes all sentence-level context the Unigram EM procedure
normally uses to learn subword boundaries -- plausibly hurting fertility
regardless of what (if anything) is injected. That confound is exactly
what P2 inherited when it adopted the same TSV method for the whole
injection sweep.

This script retrains a zero-injection control the way sp_vanilla_42k was
ACTUALLY trained: directly on corpus_moses_vanilla.txt as raw text, not a
frequency TSV. Note: our corpus here is 1.42GB -- far smaller than P1's
original 42GB corpus that caused the OOM crash -- so the workaround that
motivated the TSV switch shouldn't even be necessary at this scale.

    python CONTROL_zero_injection_v2.py

If this comes back near 1.2390 -> CONFIRMED: TSV-based training is the
actual cause, not term selection, not injection size. Fix = retrain the
whole injection sweep (236/1K/5K/10K/15K) on raw text going forward.

If it does NOT come back near 1.2390 -> something else differs too (worth
diffing corpora directly: P1's original corpus vs corpus_moses_vanilla.txt).
"""

import time
import os
import sentencepiece as spm
from pathlib import Path

CORPUS_PATH = Path(r"D:\TRANSFER\P2\00_inputs\corpus\corpus_moses_vanilla.txt")
OUTPUT_DIR = Path(r"D:\TRANSFER\P2\07_tokenizers\injection_sweep\tokenizer_CONTROL_v2_rawtext")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
model_prefix = str(OUTPUT_DIR / "tokenizer")

print("=" * 70)
print("CONTROL v2 -- zero injected terms, RAW TEXT input")
print("(matches sp_vanilla_42k's actual training method)")
print("=" * 70)
print("Training directly on corpus_moses_vanilla.txt -- no frequency TSV.")
print("ONLY difference from sp_vanilla_42k: this corpus is our current")
print("200M-word subset, not P1's original full corpus.\n")

t0 = time.time()
spm.SentencePieceTrainer.train(
    input=str(CORPUS_PATH),
    model_prefix=model_prefix,
    model_type="unigram",
    vocab_size=42_000,
    character_coverage=0.9995,
    pad_id=0,
    unk_id=1,
    bos_id=-1,
    eos_id=-1,
    pad_piece="<pad>",
    unk_piece="<unk>",
    control_symbols="<s>,</s>",
    input_sentence_size=5_000_000,
    shuffle_input_sentence=True,
    num_threads=os.cpu_count() or 4,
    train_extremely_large_corpus=True,
)
elapsed = time.time() - t0

model_path = Path(model_prefix + ".model")
if model_path.exists():
    print(f"\nSUCCESS: trained in {elapsed/60:.1f} min -> {model_path}\n")

    print("=" * 70)
    print("IMMEDIATE FERTILITY CHECK (same held-out slice as the main eval)")
    print("=" * 70)
    HELDOUT_SKIP_LINES = 1_100_000
    HELDOUT_EVAL_LINES = 50_000

    sp = spm.SentencePieceProcessor()
    sp.load(str(model_path))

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

    fertility = total_tokens / total_words if total_words else 0
    print(f"CONTROL v2 (raw text, 0 injected) held-out fertility: {fertility:.4f}")
    print("\nCompare to:")
    print("  BASELINE sp_vanilla_42k           : 1.2390")
    print("  CONTROL v1 (TSV, 0 injected)      : 1.3868")
    print("  P2_inject_236 (TSV, 236 injected) : 1.3867")
    print()
    if abs(fertility - 1.2390) < 0.02:
        print(">>> CONFIRMED: raw-text training recovers the baseline.")
        print(">>> The TSV word-frequency input format is the actual cause,")
        print(">>> inherited from P1's own OOM workaround -- not our terms.")
        print(">>> Fix: retrain the injection sweep (236/1K/5K/10K/15K) on")
        print(">>>      raw text instead of the frequency TSV, then re-run")
        print(">>>      the full evaluation.")
    else:
        print(">>> Raw-text training does NOT recover the baseline either.")
        print(">>> Something else differs too -- worth diffing corpora")
        print(">>> directly (P1's original corpus vs corpus_moses_vanilla.txt)")
        print(">>> for cleaning/preprocessing differences.")
else:
    print("FAILURE: model file not found after training call")
