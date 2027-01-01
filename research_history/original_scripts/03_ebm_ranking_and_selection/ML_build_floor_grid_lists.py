"""
ML_build_floor_grid_lists.py -- build the term lists for the frequency-floor
x top-N sweep, from the already-scored EBM pool.

WHY A GRID, AND WHY EMPIRICAL:
The EBM ranking is confirmed correct for semantic importance (the geometric-
mean fix verified this), but it ranks almost purely by rarity -- terms
occurring 5-10 times in a 161M-token corpus dominate the top, and cannot
meaningfully move fertility no matter how important they are. A frequency
floor removes candidates that are mechanically incapable of helping. The
floor value and the injection size N are NOT picked by eye -- this grid
feeds the same tokenizer fertility/MeSH test that found the real injection
optimum earlier in this project, and the data decides, not inspection.

floor=0 is included deliberately as the "no floor" baseline -- the same
condition already run once (KEEP LIST 0/10,000 overlap) -- so the grid
shows directly whether a floor helps at all, not just which floor is best.

This script does NOT touch KEEP LIST for selection -- it is reported in the
summary purely as a descriptive sanity check, exactly as agreed, never as a
criterion any list is chosen by.

Usage:
    python ML_build_floor_grid_lists.py
"""

from pathlib import Path

import pandas as pd

POOL_PATH = Path(r"D:\TRANSFER\P2\ML\output\P2_ML_ranked_pool.tsv")
KEEP_LIST_PATH = Path(r"D:\TRANSFER\P2\00_inputs\baselines\KEEP LIST.txt")
OUT_DIR = Path(r"D:\TRANSFER\P2\ML\output\floor_grid_lists")

FLOORS = [0, 50, 100, 200]
TOP_NS = [500, 1000, 2000]


def load_keep_list(path):
    terms = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "{" in line or "}" in line or line.endswith(":"):
                continue
            terms.append(line.lower())
    return set(terms)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("Building frequency-floor x top-N grid term lists")
    print("=" * 70)

    print(f"\nLoading ranked pool: {POOL_PATH}")
    pool = pd.read_csv(POOL_PATH, sep="\t", usecols=["term", "frequency", "ml_score", "ml_rank"],
                       keep_default_na=False)
    print(f"Loaded {len(pool):,} candidates")
    assert len(pool) > 5_000_000, f"expected ~5.48M rows, got {len(pool):,} -- wrong file?"
    assert pool["ml_rank"].is_monotonic_increasing, "pool is not sorted by ml_rank -- check the input file"

    keep_terms = load_keep_list(KEEP_LIST_PATH) if KEEP_LIST_PATH.exists() else set()
    if keep_terms:
        print(f"KEEP LIST loaded ({len(keep_terms)} terms) -- reported per list below as a "
              f"descriptive sanity check only, never used to pick anything.")

    manifest_rows = []
    print(f"\n{'Floor':>6} {'N':>6} {'File':<35} {'MinFreq':>8} {'MedFreq':>8} {'KEEP overlap':>13}")
    for floor in FLOORS:
        eligible = pool[pool["frequency"] >= floor] if floor > 0 else pool
        for n in TOP_NS:
            top_n = eligible.head(n)
            terms = top_n["term"].tolist()
            fname = f"terms_floor{floor}_N{n}.txt"
            out_path = OUT_DIR / fname
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(terms) + "\n")

            min_f = top_n["frequency"].min() if len(top_n) else float("nan")
            med_f = top_n["frequency"].median() if len(top_n) else float("nan")
            keep_overlap = sum(1 for t in terms if t in keep_terms) if keep_terms else -1
            print(f"{floor:>6} {n:>6} {fname:<35} {min_f:>8.0f} {med_f:>8.0f} "
                  f"{keep_overlap if keep_overlap >= 0 else 'n/a':>13}")
            manifest_rows.append({
                "floor": floor, "n": n, "file": fname, "n_terms_written": len(terms),
                "min_frequency": min_f, "median_frequency": med_f,
                "keep_list_overlap": keep_overlap,
            })

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = OUT_DIR / "manifest.tsv"
    manifest.to_csv(manifest_path, sep="\t", index=False)
    print(f"\nSaved manifest: {manifest_path}")
    print(f"Saved {len(manifest_rows)} term list files to: {OUT_DIR}")
    print("\nNext: upload this whole folder to Drive at")
    print("MyDrive/TRANSFER/tokenizer_ready/floor_grid_lists/")
    print("then run the Colab sweep notebook.")


if __name__ == "__main__":
    main()
