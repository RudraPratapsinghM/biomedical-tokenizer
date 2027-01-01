from pathlib import Path
import csv
import hashlib
import sys


def main():
    A1 = Path(__file__).resolve().parents[1]
    A2 = list(csv.DictReader((A1 / "reports" / "PROVENANCE.csv").open(encoding="utf-8", newline="")))
    A3 = []
    for B1 in A2:
        B2 = A1 / B1["destination"]
        if not B2.is_file() or hashlib.sha256(B2.read_bytes()).hexdigest() != B1["sha256"]:
            A3.append(B1["destination"])
    print(f"Provenance entries: {len(A2)}; missing/mismatched: {len(A3)}")
    for B1 in A3[:25]:
        print(B1)
    return 1 if A3 else 0


if __name__ == "__main__":
    sys.exit(main())
