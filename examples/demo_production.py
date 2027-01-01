from pathlib import Path
import argparse
import sentencepiece as spm


def main():
    A1 = argparse.ArgumentParser()
    A1.add_argument("--text", default="patients with chronic inflammatory disease")
    A1.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "models" / "p3_42k" / "tokenizer.model")
    A2 = A1.parse_args()
    A3 = spm.SentencePieceProcessor(model_file=str(A2.model))
    A4 = A3.encode(A2.text, out_type=int)
    print("Vocabulary size:", A3.get_piece_size())
    print("Text:", A2.text)
    print("Token IDs:", A4)
    print("Pieces:", [A3.id_to_piece(B1) for B1 in A4])
    print("Emitted IDs:", len(A4))
    print("Decoded:", A3.decode(A4))


if __name__ == "__main__":
    main()
