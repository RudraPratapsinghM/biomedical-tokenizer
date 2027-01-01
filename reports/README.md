# Manifest and audit reports

`PROVENANCE.csv` lists each file copied from original ZIP archives or the previous Stage 6 prototype, including source member path, byte size and SHA-256. `SOURCE_SELECTION_REPORT.md` describes where new evidence was found and what was intentionally omitted.

These records document where the released files came from. Historical scripts are kept in `research_history/` for reference; they may contain paths from the original working environment and are not needed to use the tokenizer.

## Changes made for release

`PROVENANCE.csv` keeps the original hashes, so `python scripts/verify_provenance.py` reports the following files as missing or mismatched. This is expected.

- **13 notebooks in `research_history/colab_notebooks/`:** Colab account metadata (name and account ID) and one Drive file ID were removed. Code cells and outputs are unchanged.
- **`research_history/original_scripts/10_p2_final_build_and_test_suite/common.py`:** the collected file was an unrelated third-party file with the same name. It was replaced with the project's own version, `common__alt_d165aadc.py`.
- **`research_history/alternate_versions/10_p2_final_build_and_test_suite/common__alt_80ccfe16.py`:** removed, because it was another copy of that unrelated file.
- **`docs/google_drive_archive_guide.md`:** removed, because it listed private Drive links.
- **`requirements.txt` and `docs/data_and_license.md`:** updated for release.
