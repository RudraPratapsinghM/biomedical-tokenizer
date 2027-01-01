"""
Check the full Moses corpus against the validated dev corpus.
READ-ONLY: this script never modifies any corpus file. It prints to the
screen and also saves everything to corpus_check_report.txt.

Checks:
  1. Charge notation (Ca2+ etc.): how many stayed intact vs got split
  2. Fe3O4 spacing: was the space already in the source text, or did
     Moses add it?
  3. First 2,000 lines vs the validated dev corpus: how many lines
     differ, and which token changes are most common
"""

import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import islice
from pathlib import Path

DEV = Path(r"D:\TRANSFER\P2\00_inputs\corpus\corpus_moses_vanilla.txt")
NEW = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_moses.txt")
MOSES_CHUNK = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_moses_chunks\chunk_000030.txt")
STAGE2_CHUNK = Path(r"D:\TRANSFER\P2\10_full_corpus_run\_stage2_chunks\chunk_000030.txt")
REPORT = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_check_report.txt")
N_COMPARE = 2000

_report_lines = []


def out(text=""):
    print(text)
    _report_lines.append(text)


def short(s, n=70):
    return s if len(s) <= n else s[: n - 3] + "..."


def open_text(path):
    return open(path, "r", encoding="utf-8", errors="replace")


def check_charges():
    out("=" * 70)
    out("CHECK 1: charge notation in one full-corpus chunk (chunk_000030)")
    out("=" * 70)
    if not MOSES_CHUNK.exists():
        out(f"SKIPPED -- not found: {MOSES_CHUNK}")
        return
    intact_re = re.compile(r"\b(?:Ca|Mg|Zn|Fe|Cu|Mn)\d\+")
    split_re = re.compile(r"\b(?:Ca|Mg|Zn|Fe|Cu|Mn)\d \+")
    intact = split = 0
    with open_text(MOSES_CHUNK) as f:
        for line in f:
            intact += len(intact_re.findall(line))
            split += len(split_re.findall(line))
    out(f"charge notation intact (e.g. Ca2+):  {intact:,}")
    out(f"charge notation split  (e.g. Ca2 +): {split:,}")
    if intact == 0:
        out("-> No intact charges found at all. Unexpected -- tell Claude.")
    elif split <= intact * 0.01:
        out("-> Split cases are negligible. Charge protection is working.")
    else:
        out("-> Split cases are a real fraction of intact ones. Tell Claude.")
    out()


def check_fe3o4():
    out("=" * 70)
    out("CHECK 2: 'Fe3 O4' -- was the space in the source, or added by Moses?")
    out("=" * 70)
    for label, path in (("before Moses (Stage 2 output)", STAGE2_CHUNK),
                        ("after Moses  (final corpus)  ", MOSES_CHUNK)):
        if not path.exists():
            out(f"{label}: SKIPPED -- not found: {path}")
            continue
        joined = spaced = 0
        example = None
        with open_text(path) as f:
            for line in f:
                j = line.count("Fe3O4")
                s = line.count("Fe3 O4")
                joined += j
                spaced += s
                if example is None and (j or s):
                    k = line.find("Fe3O4") if j else line.find("Fe3 O4")
                    example = line[max(0, k - 30): k + 40].strip()
        out(f"{label}: 'Fe3O4' x {joined:,}   'Fe3 O4' x {spaced:,}")
        if example:
            out(f"    example: ...{example}...")
    out("-> If 'before Moses' already shows 'Fe3 O4', the space was in the source.")
    out("   If it shows only 'Fe3O4' and 'after' shows 'Fe3 O4', Moses added it.")
    out()


def check_against_dev():
    out("=" * 70)
    out(f"CHECK 3: first {N_COMPARE:,} lines vs the validated dev corpus")
    out("=" * 70)
    if not DEV.exists() or not NEW.exists():
        out(f"SKIPPED -- missing file. dev exists: {DEV.exists()}, new exists: {NEW.exists()}")
        return
    with open_text(DEV) as f:
        dev = [l.rstrip("\n") for l in islice(f, N_COMPARE)]
    with open_text(NEW) as f:
        new = [l.rstrip("\n") for l in islice(f, N_COMPARE)]
    n = min(len(dev), len(new))
    diff_idx = [i for i in range(n) if dev[i] != new[i]]
    out(f"lines compared: {n:,}")
    out(f"lines that differ: {len(diff_idx):,} ({len(diff_idx) / max(n, 1) * 100:.1f}%)")
    if diff_idx:
        out(f"first differing line numbers: {[i + 1 for i in diff_idx[:10]]}")

    if len(diff_idx) > n * 0.5:
        out("-> More than half the lines differ. The two files are probably not")
        out("   lined up (different abstracts on the same line numbers), so a")
        out("   token comparison would be meaningless. Tell Claude this number.")
        out()
        return

    changes = Counter()
    for i in diff_idx:
        a, b = dev[i].split(), new[i].split()
        sm = SequenceMatcher(None, a, b, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                changes[(" ".join(a[i1:i2]), " ".join(b[j1:j2]))] += 1

    out()
    out("Most common token changes (dev corpus  ->  new pipeline):")
    for (a, b), c in changes.most_common(25):
        out(f"  {c:>5}x   [{short(a)}]   ->   [{short(b)}]")
    out()
    out(f"distinct kinds of change: {len(changes):,}")
    out()


def main():
    out("Moses corpus check -- read only, nothing is modified")
    out()
    check_charges()
    check_fe3o4()
    check_against_dev()
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(_report_lines) + "\n")
    out(f"Report saved to: {REPORT}")


if __name__ == "__main__":
    main()
