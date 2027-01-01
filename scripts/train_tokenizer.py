import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.tokenizer import load_terms, prepare_corpus, save_manifest, train_tokenizer


def main():
    A1 = argparse.ArgumentParser()
    A1.add_argument("--source", type=Path, required=True)
    A1.add_argument("--terms", type=Path, required=True)
    A1.add_argument("--prefix", type=Path, required=True)
    A1.add_argument("--config", type=Path)
    A1.add_argument("--clean-input", type=Path)
    A1.add_argument("--expected-source-sha256")
    A1.add_argument("--expected-clean-sha256")
    A1.add_argument("--expected-lines", type=int)
    A1.add_argument("--expected-terms-sha256")
    A1.add_argument("--demo", action="store_true")
    A2 = A1.parse_args()
    A3 = json.loads(A2.config.read_text(encoding="utf-8")) if A2.config else {}
    if A2.demo:
        A3.update({"vocab_size": 512, "input_sentence_size": 0, "train_extremely_large_corpus": False, "hard_vocab_limit": False})
    A4 = load_terms(A2.terms, 100 if not A2.demo else len([A5 for A5 in A2.terms.read_text(encoding="utf-8-sig").splitlines() if A5.strip()]))
    A5 = A2.source
    A6 = {}
    if A2.clean_input:
        A6 = prepare_corpus(A2.source, A2.clean_input, A2.expected_source_sha256, A2.expected_clean_sha256, A2.expected_lines)
        A5 = A2.clean_input
    elif any((A2.expected_source_sha256, A2.expected_clean_sha256, A2.expected_lines)):
        A1.error("Expected corpus hashes require --clean-input")
    A7 = train_tokenizer(A5, A2.prefix, A4, A3, A2.expected_terms_sha256)
    save_manifest(A2.prefix.with_suffix(".json"), {**A7, **A6, "recipe": A3, "phrase_count": len(A4)})
    print("Model:", A2.prefix.with_suffix(".model"))
    print("Manifest:", A2.prefix.with_suffix(".json"))


if __name__ == "__main__":
    main()
