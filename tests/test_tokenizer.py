import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.tokenizer import STRUCTURE_TOKENS, anchored_symbols, clean_markers, load_terms, manual_decode, manual_encode, prepare_corpus, terms_sha256, train_tokenizer


class TestTokenizer(unittest.TestCase):
    def test_approved_terms(self):
        A1 = Path(__file__).resolve().parent.parent / "examples" / "approved_100_terms.txt"
        A2 = load_terms(A1)
        self.assertEqual(len(A2), 100)
        self.assertEqual(terms_sha256(A2), "788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93")
        self.assertTrue(all(A3.startswith("▁") for A3 in anchored_symbols(A2)))

    def test_marker_stripping(self):
        self.assertEqual(clean_markers("<|title|> A  <|abstract|> B <|endoftext|>"), "A B")

    def test_manual_encoder(self):
        A1 = MagicMock()
        A1.piece_to_id.side_effect = lambda A2: {STRUCTURE_TOKENS[0]: 300, STRUCTURE_TOKENS[1]: 301}.get(A2, 1)
        A1.unk_id.return_value = 1
        A1.encode.side_effect = lambda A2, out_type: [len(A2)]
        A2 = manual_encode(A1, "<|title|>Alpha<|abstract|>Beta")
        self.assertEqual(A2, [300, 5, 301, 4])
        A1.decode.side_effect = lambda A3: "".join("Alpha" if A4 == 5 else "Beta" for A4 in A3)
        self.assertEqual(manual_decode(A1, A2, True), "<|title|>Alpha<|abstract|>Beta")

    def test_missing_marker(self):
        A1 = MagicMock()
        A1.piece_to_id.return_value = 1
        A1.unk_id.return_value = 1
        with self.assertRaises(ValueError):
            manual_encode(A1, "<|title|>Hello")

    def test_prepare_corpus(self):
        with tempfile.TemporaryDirectory() as A1:
            A2 = Path(A1) / "original.txt"
            A3 = Path(A1) / "clean.txt"
            A2.write_bytes(b"<|title|> Alpha  <|abstract|> Beta\n\nGamma\n")
            A4 = prepare_corpus(A2, A3)
            self.assertEqual(A3.read_text(), "Alpha Beta\nGamma\n")
            self.assertEqual(A4["lines"], 2)
            self.assertEqual(A4["source_sha256"], hashlib.sha256(A2.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "provenance"):
                prepare_corpus(A2, A3, expected_lines=3)
            self.assertFalse(A3.exists())

    def test_training_settings_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as A1:
            A2 = Path(A1) / "tokenizer"
            with patch("biomed_tokenizer.tokenizer.train.spm.SentencePieceTrainer.train", side_effect=RuntimeError("stop after settings")) as A3:
                with self.assertRaisesRegex(RuntimeError, "stop after settings"):
                    train_tokenizer("input.txt", A2, ["patients with"])
                A4 = A3.call_args.kwargs
                self.assertEqual(A4["vocab_size"], 42000)
                self.assertEqual(A4["user_defined_symbols"], ["▁patients▁with"])
                self.assertEqual(A4["control_symbols"], ["<s>", "</s>", *STRUCTURE_TOKENS])
                self.assertTrue(A4["byte_fallback"])
                self.assertEqual(A4["seed_sentencepiece_size"], 1000000)
                self.assertAlmostEqual(A4["shrinking_factor"], 0.75)
            A2.with_suffix(".model").write_bytes(b"already trained")
            with self.assertRaises(FileExistsError):
                train_tokenizer("input.txt", A2, ["patients with"])


if __name__ == "__main__":
    unittest.main()
