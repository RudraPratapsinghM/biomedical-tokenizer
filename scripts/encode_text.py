import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.tokenizer import load_tokenizer, manual_decode, manual_encode


def main():
    A1 = argparse.ArgumentParser()
    A1.add_argument("--model", type=Path, required=True)
    A1.add_argument("--text", required=True)
    A2 = A1.parse_args()
    A3 = load_tokenizer(A2.model)
    A4 = manual_encode(A3, A2.text)
    print("IDs:", A4)
    print("Pieces:", [A3.id_to_piece(A5) for A5 in A4])
    print("Decoded:", manual_decode(A3, A4))
    print("Markers restored:", manual_decode(A3, A4, restore_markers=True))


if __name__ == "__main__":
    main()
