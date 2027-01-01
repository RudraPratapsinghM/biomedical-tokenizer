"""
Biomedical Tokenizer Trainer
==============================
Trains two tokenizers, downloads one.
Run benchmark_tokenizers.py separately after this.

Tokenizer 1: yours_44k_warm
  - 44K vocab BPE (matches BioGPT scale)
  - Trained on corpus_moses.txt (Moses preprocessed)
  - Warm start from preseed_final.txt

Tokenizer 2: cold_44k_bpe
  - 44K vocab BPE
  - Same Moses corpus, cold start
  - Ablation: isolates warm-start effect

Tokenizer 3: biogpt_42k
  - Downloaded from HuggingFace
  - Requires: pip install sentencepiece

Input files:
  corpus_moses.txt      Moses-preprocessed corpus (full file)
  preseed_final.txt     236 curated warm-start tokens

Output:
  trained_tokenizers/
    yours_44k_warm/vocab.json + merges.txt + config
    cold_44k_bpe/vocab.json + merges.txt + config
    biogpt_42k/HuggingFace format + config

Usage (Windows):
  python train_tokenizers.py ^
      --corpus     D:\\TRANSFER\\tokenizer_ready\\corpus_moses.txt ^
      --preseed    D:\\TRANSFER\\tokenizer_ready\\preseed_final.txt ^
      --output_dir D:\\TRANSFER\\trained_tokenizers

  No internet:
      --skip_biogpt
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


def fmt_time(s):
    return str(timedelta(seconds=int(s)))


def ensure_installed(*packages):
    for pkg in packages:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            print(f"  Installing {pkg}...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", pkg, "-q"]
            )


def load_preseed(path):
    special = []
    added   = []
    if not path or not Path(path).exists():
        print("  No preseed — cold start")
        return special, added
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            tok = line.strip()
            if not tok or tok.startswith('#'):
                continue
            if tok.startswith('<|') and tok.endswith('|>'):
                special.append(tok)
            else:
                added.append(tok)
    print(f"  Special tokens : {len(special)}")
    print(f"  Added tokens   : {len(added)}")
    return special, added


def save_config(path, cfg):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)


def train_yours(corpus_path, preseed_path, output_dir):
    from tokenizers import ByteLevelBPETokenizer

    VOCAB = 44_000
    name  = "yours_44k_warm"
    out   = Path(output_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Training  : {name}")
    print(f"  Vocab     : {VOCAB:,}")
    print(f"  Corpus    : {corpus_path}")
    print(f"  Preseed   : {preseed_path}")
    print(f"{'='*60}")

    special, added = load_preseed(preseed_path)

    t0 = time.time()
    tok = ByteLevelBPETokenizer()
    tok.train(
        files          = [str(corpus_path)],
        vocab_size     = VOCAB,
        min_frequency  = 2,
        special_tokens = special + added,
        show_progress  = True,
    )
    tok.save_model(str(out))
    elapsed = time.time() - t0

    save_config(out / "tokenizer_config.json", {
        "name":               name,
        "vocab_size":         VOCAB,
        "corpus":             str(corpus_path),
        "preseed":            str(preseed_path),
        "special_tokens":     special,
        "added_tokens_count": len(added),
        "min_frequency":      2,
        "moses_preprocessed": True,
        "trained_at":         datetime.now().isoformat(),
        "training_time":      fmt_time(elapsed),
    })

    print(f"\n  Done in {fmt_time(elapsed)}")
    print(f"  Saved   : {out}")
    return out


def train_cold(corpus_path, output_dir):
    from tokenizers import ByteLevelBPETokenizer

    VOCAB = 44_000
    name  = "cold_44k_bpe"
    out   = Path(output_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Training  : {name}")
    print(f"  Vocab     : {VOCAB:,}")
    print(f"  Corpus    : {corpus_path}")
    print(f"  Preseed   : none (cold start)")
    print(f"{'='*60}")

    t0 = time.time()
    tok = ByteLevelBPETokenizer()
    tok.train(
        files          = [str(corpus_path)],
        vocab_size     = VOCAB,
        min_frequency  = 2,
        special_tokens = ["<|endoftext|>"],
        show_progress  = True,
    )
    tok.save_model(str(out))
    elapsed = time.time() - t0

    save_config(out / "tokenizer_config.json", {
        "name":               name,
        "vocab_size":         VOCAB,
        "corpus":             str(corpus_path),
        "preseed":            None,
        "min_frequency":      2,
        "moses_preprocessed": True,
        "trained_at":         datetime.now().isoformat(),
        "training_time":      fmt_time(elapsed),
    })

    print(f"\n  Done in {fmt_time(elapsed)}")
    print(f"  Saved   : {out}")
    return out


def download_biogpt(output_dir):
    from transformers import AutoTokenizer

    name = "biogpt_42k"
    out  = Path(output_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Downloading : {name}")
    print(f"  Source      : microsoft/biogpt")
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
        print(f"  Run: pip install sentencepiece")
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus",      required=True)
    p.add_argument("--preseed",     default=None)
    p.add_argument("--output_dir",  required=True)
    p.add_argument("--skip_biogpt", action="store_true")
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
    ensure_installed("tokenizers", "transformers", "sentencepiece")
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
    print(f"  Next       : run benchmark_tokenizers.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
