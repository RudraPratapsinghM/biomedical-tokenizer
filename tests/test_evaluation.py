import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.evaluation import audit_roundtrips, classify_roundtrip, compare_counts, encode_counts, evaluate_models, load_documents, load_mesh, summarize_counts, unicode_group, unicode_summary


class TestEvaluation(unittest.TestCase):
    def test_all_ids_counted(self):
        A1 = MagicMock()
        A1.unk_id.return_value = 1
        A1.encode.return_value = [[4, 3, 3, 1], [5, 5]]
        self.assertEqual(encode_counts(A1, ["a", "b"]), {"tokens": [4, 2], "unknown": [1, 0]})
        A1.encode.assert_called_once_with(["a", "b"], out_type=int)

    def test_huggingface_no_special_tokens(self):
        A1 = MagicMock()
        A1.unk_token_id = 0
        A1.return_value = {"input_ids": [[0, 8], [4]]}
        self.assertEqual(encode_counts(A1, ["a", "b"], "huggingface"), {"tokens": [2, 1], "unknown": [1, 0]})
        self.assertFalse(A1.call_args.kwargs["add_special_tokens"])
        self.assertFalse(A1.call_args.kwargs["truncation"])

    def test_summary_and_comparison(self):
        A1 = summarize_counts([3, 4], [2, 3], [0, 1], [True, False])
        self.assertEqual(A1["total_tokens"], 7)
        self.assertEqual(A1["fertility"], 1.4)
        self.assertEqual(A1["unknown_tokens"], 1)
        self.assertEqual(A1["ascii_fertility"], 1.5)
        self.assertEqual(compare_counts([3, 4, 5], [4, 4, 3]), {"token_reduction_pct": (1 - 12 / 11) * 100, "tokens_saved": -1, "wins": 1, "ties": 1, "losses": 1})

    def test_mesh_and_document_loaders(self):
        with tempfile.TemporaryDirectory() as A1:
            A2 = Path(A1) / "docs.tsv"
            with A2.open("w", encoding="utf-8", newline="") as A3:
                A4 = csv.writer(A3, delimiter="\t")
                A4.writerow(["title_tok", "abstract_tok"])
                A4.writerow(["<|title|> Alpha", "<|abstract|> Beta  gamma"])
                A4.writerow(["", ""])
            self.assertEqual(load_documents(A2), ["Alpha Beta gamma"])
            A5 = Path(A1) / "mesh.tsv"
            A5.write_text("original_term\tdeinverted_variant\nHeart Diseases\t\nNeoplasms\tTumors\n", encoding="utf-8")
            self.assertEqual(load_mesh(A5), ["Heart Diseases", "Tumors"])

    def test_matched_models_and_mesh(self):
        A1 = MagicMock()
        A1.unk_id.return_value = 1
        A1.encode.side_effect = [[[5, 6], [4]], [[7, 8]], [[8]]]
        A2, A3 = evaluate_models(["two words", "single"], {"P3": (A1, "sentencepiece")}, ["Heart Disease"])
        self.assertEqual(A2["models"]["P3"]["total_tokens"], 3)
        self.assertEqual(A2["models"]["P3"]["mesh_tokens_per_descriptor"], 2)
        self.assertEqual(A2["models"]["P3"]["mesh_lowercase_tokens_per_descriptor"], 1)
        self.assertEqual(A3["P3"], [2, 1])

    def test_unicode_grouping(self):
        self.assertEqual(unicode_group("Plain text"), "A_ASCII_only")
        self.assertEqual(unicode_group("Dose ± 3 mg"), "B_nonASCII_no_nonLatin_letters")
        self.assertEqual(unicode_group("Привет мир"), "D_substantial_nonLatin_script")
        self.assertEqual(unicode_summary(["hello world", "Привет мир"], [3, 4])["D_substantial_nonLatin_script"]["fertility"], 2)

    def test_roundtrip_classes(self):
        self.assertEqual(classify_roundtrip("A", "A"), "exact")
        self.assertEqual(classify_roundtrip("Ａ", "A"), "nfkc_equivalent")
        self.assertEqual(classify_roundtrip("A  B", "A B"), "nfkc_or_whitespace_equivalent")
        self.assertEqual(classify_roundtrip("A\u200bB", "AB"), "invisible_formatting_removed")
        A1 = MagicMock()
        A1.unk_id.return_value = 1
        A1.encode.side_effect = [[3], [1, 4]]
        A1.decode.side_effect = ["A", "AB"]
        A2 = audit_roundtrips(A1, ["A", "A\u200bB"])
        self.assertEqual(A2["tested"], 2)
        self.assertEqual(A2["mismatches"], 1)
        self.assertEqual(A2["unknown_tokens"], 1)

    def test_invalid_input_guardrails(self):
        with self.assertRaises(ValueError):
            summarize_counts([1], [0])
        with self.assertRaises(ValueError):
            compare_counts([1], [1, 2])
        with self.assertRaises(ValueError):
            encode_counts(MagicMock(), ["x"], batch_size=0)


if __name__ == "__main__":
    unittest.main()
