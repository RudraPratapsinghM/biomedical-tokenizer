from pathlib import Path
import hashlib
import json
import sys


def digest(A1):
    return hashlib.sha256(Path(A1).read_bytes()).hexdigest()


def main():
    A1 = Path(__file__).resolve().parents[1]
    A2 = A1 / "models" / "p3_42k"
    A3 = json.loads((A2 / "build_manifest.json").read_text(encoding="utf-8"))
    A4 = (A2 / "approved_100_terms.txt").read_text(encoding="utf-8").splitlines()
    A5 = {
        "model_sha256_matches_manifest": digest(A2 / "tokenizer.model") == A3["model_sha256"],
        "100_unique_terms": len(A4) == len(set(A4)) == 100,
        "approved_terms_sha256_matches_manifest": hashlib.sha256("\n".join(A4).encode("utf-8")).hexdigest() == A3["terms_sha256"],
        "vocab_size_in_manifest": A3["vocab_size"] == 42000,
        "eight_markers_in_manifest": A3["marker_count"] == 8,
    }
    A6 = json.loads((A1 / "evidence" / "main" / "historical_200621_docs.json").read_text(encoding="utf-8"))
    A7 = A6["models"]
    A5["historic_token_savings_match"] = A7["BioGPT"]["total_tokens"] - A7["HYBRID70_30"]["total_tokens"] == 615216
    A8 = json.loads((A1 / "evidence" / "main" / "retrospective_v4_results.json").read_text(encoding="utf-8"))
    A9 = A8["formats"]["raw_whitespace_collapsed"]["scores"]
    A5["retrospective_token_savings_match"] = A9["BioGPT_published"]["tokens"] - A9["P3_42K"]["tokens"] == 1837
    print(json.dumps(A5, indent=2))
    return 0 if all(A5.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
