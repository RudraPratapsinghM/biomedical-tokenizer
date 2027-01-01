"""
Biomedical Tokenizer Trainer
==============================
Trains two tokenizers and downloads one.
Run benchmark_tokenizers.py separately after this completes.

Tokenizer 1: yours_40k_warm
  - 40K vocab BPE
  - Trained on your preprocessed biomedical corpus
  - Warm start: preseed_final.txt forces biomedical terms to stay whole

Tokenizer 2: cold_32k_bpe
  - 32K vocab BPE
  - Same corpus, cold start, no preseed
  - Ablation: isolates effect of your curation

Tokenizer 3: biogpt_42k
  - Downloaded from HuggingFace (microsoft/biogpt)
  - No training needed
  - Strong existing biomedical baseline

Input files:
  corpus_preprocessed.txt    training data (full file, every line)
  preseed_final.txt          warm-start vocabulary (tokenizer 1 only)

Output files:
  trained_tokenizers/
    yours_40k_warm/vocab.json
    yours_40k_warm/merges.txt
    yours_40k_warm/tokenizer_config.json
    cold_32k_bpe/vocab.json
    cold_32k_bpe/merges.txt
    cold_32k_bpe/tokenizer_config.json
    biogpt_42k/  (HuggingFace format)

Usage (Windows):
  python train_tokenizers.py ^
      --corpus     D:\\TRANSFER\\tokenizer_ready\\corpus_preprocessed.txt ^
      --preseed    D:\\TRANSFER\\tokenizer_ready\\preseed_final.txt ^
      --output_dir D:\\TRANSFER\\trained_tokenizers

  Skip BioGPT if no internet:
      --skip_biogpt
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


# ── Dependency check ───────────────────────────────────────────────────────────

def ensure_installed(*packages):
    for pkg in packages:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            print(f"  Installing {pkg}...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", pkg, "-q"]
            )


# ── Helpers ────────────────────────────────────────────────────────────────────

def fmt_time(seconds):
    return str(timedelta(seconds=int(seconds)))


def load_preseed(preseed_path):
    """
    Load preseed file.
    Returns (special_tokens, added_tokens).
      special_tokens : <|...|> format tokens
      added_tokens   : everything else (biomedical vocabulary)
    """
    special = []
    added   = []

    if not preseed_path or not Path(preseed_path).exists():
        print("  WARNING: no preseed file found — training cold start")
        return special, added

    with open(preseed_path, "r", encoding="utf-8") as f:
        for line in f:
            tok = line.strip()
            if not tok or tok.startswith("#"):
                continue
            if tok.startswith("<|") and tok.endswith("|>"):
                special.append(tok)
            else:
                added.append(tok)

    print(f"  Special tokens loaded : {len(special)}")
    print(f"  Added tokens loaded   : {len(added)}")
    return special, added


def save_config(path, config):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


# ── Tokenizer 1: Your 40K warm-start BPE ──────────────────────────────────────

def train_yours(corpus_path, preseed_path, output_dir):
    from tokenizers import ByteLevelBPETokenizer

    VOCAB_SIZE = 40_000
    name       = "yours_40k_warm"
    out        = Path(output_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Training  : {name}")
    print(f"  Vocab     : {VOCAB_SIZE:,}")
    print(f"  Corpus    : {corpus_path}")
    print(f"  Preseed   : {preseed_path}")
    print(f"{'='*60}")

    special, added = load_preseed(preseed_path)
    all_special    = special + added

    t0 = time.time()

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files          = [str(corpus_path)],
        vocab_size     = VOCAB_SIZE,
        min_frequency  = 2,
        special_tokens = all_special,
        show_progress  = True,
    )

    tokenizer.save_model(str(out))
    elapsed = time.time() - t0

    save_config(out / "tokenizer_config.json", {
        "name":               name,
        "vocab_size":         VOCAB_SIZE,
        "corpus":             str(corpus_path),
        "preseed":            str(preseed_path),
        "special_tokens":     special,
        "added_tokens_count": len(added),
        "min_frequency":      2,
        "trained_at":         datetime.now().isoformat(),
        "training_time":      fmt_time(elapsed),
    })

    print(f"\n  Done in {fmt_time(elapsed)}")
    print(f"  Saved   : {out}")
    return out


# ── Tokenizer 2: Cold 32K BPE ─────────────────────────────────────────────────

def train_cold(corpus_path, output_dir):
    from tokenizers import ByteLevelBPETokenizer

    VOCAB_SIZE = 32_000
    name       = "cold_32k_bpe"
    out        = Path(output_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Training  : {name}")
    print(f"  Vocab     : {VOCAB_SIZE:,}")
    print(f"  Corpus    : {corpus_path}")
    print(f"  Preseed   : none (cold start)")
    print(f"{'='*60}")

    t0 = time.time()

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files          = [str(corpus_path)],
        vocab_size     = VOCAB_SIZE,
        min_frequency  = 2,
        special_tokens = ["<|endoftext|>"],
        show_progress  = True,
    )

    tokenizer.save_model(str(out))
    elapsed = time.time() - t0

    save_config(out / "tokenizer_config.json", {
        "name":          name,
        "vocab_size":    VOCAB_SIZE,
        "corpus":        str(corpus_path),
        "preseed":       None,
        "min_frequency": 2,
        "trained_at":    datetime.now().isoformat(),
        "training_time": fmt_time(elapsed),
    })

    print(f"\n  Done in {fmt_time(elapsed)}")
    print(f"  Saved   : {out}")
    return out


# ── Tokenizer 3: BioGPT download ──────────────────────────────────────────────

def download_biogpt(output_dir):
    from transformers import AutoTokenizer

    name = "biogpt_42k"
    out  = Path(output_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Downloading : {name}")
    print(f"  Source      : microsoft/biogpt (HuggingFace)")
    print(f"{'='*60}")

    try:
        t0  = time.time()
        tok = AutoTokenizer.from_pretrained("microsoft/biogpt")
        tok.save_pretrained(str(out))
        elapsed = time.time() - t0

        save_config(out / "tokenizer_config.json", {
            "name":          name,
            "vocab_size":    tok.vocab_size,
            "source":        "microsoft/biogpt",
            "downloaded_at": datetime.now().isoformat(),
            "download_time": fmt_time(elapsed),
        })

        print(f"  Vocab size : {tok.vocab_size:,}")
        print(f"  Done in    : {fmt_time(elapsed)}")
        print(f"  Saved      : {out}")
        return out

    except Exception as e:
        print(f"  FAILED: {e}")
        print(f"  Check internet or use --skip_biogpt")
        return None


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Biomedical Tokenizer Trainer")
    p.add_argument("--corpus",      required=True,
                   help="Full preprocessed corpus file (every line used)")
    p.add_argument("--preseed",     default=None,
                   help="preseed_final.txt for warm-start tokenizer")
    p.add_argument("--output_dir",  required=True,
                   help="Directory to save all trained tokenizers")
    p.add_argument("--skip_biogpt", action="store_true",
                   help="Skip BioGPT download (use if no internet)")
    args = p.parse_args()

    corpus_path = Path(args.corpus)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not corpus_path.exists():
        print(f"ERROR: corpus not found: {corpus_path}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Biomedical Tokenizer Trainer")
    print(f"  Corpus     : {corpus_path}")
    print(f"  Output dir : {output_dir}")
    print(f"  Started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    print("\nChecking dependencies...")
    ensure_installed("tokenizers", "transformers")
    print("  OK\n")

    t_total = time.time()

    train_yours(corpus_path, args.preseed, output_dir)
    train_cold(corpus_path, output_dir)

    if not args.skip_biogpt:
        download_biogpt(output_dir)
    else:
        print(f"\n  Skipping BioGPT (--skip_biogpt)")

    print(f"\n{'='*60}")
    print(f"  ALL TRAINING COMPLETE")
    print(f"  Total time : {fmt_time(time.time() - t_total)}")
    print(f"  Output     : {output_dir}")
    print(f"\n  Next step  : run benchmark_tokenizers.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
