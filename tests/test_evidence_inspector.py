import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from check_offline import sha256_file
from evidence_inspector import inspect_evidence


class EvidenceInspectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.original = self.root / "manual.pdf"
        self.original.write_bytes(b"%PDF-test fixture")
        self.searcher = SimpleNamespace(pos={"quote-1": 0},
            chunks=[{"source": "manual.pdf", "text": "Исходная цитата", "page": 3}],
            documents=[{"source": "manual.pdf", "sha256": sha256_file(self.original)}])

    def tearDown(self):
        self.temp.cleanup()

    def test_hash_matched_original_has_page_and_local_url(self):
        result = inspect_evidence(self.searcher, "quote-1", self.root)
        self.assertTrue(result["original_matches_index"])
        self.assertEqual(result["page"], 3)
        self.assertEqual(result["original_url"], "/doc/manual.pdf?sha256=" + sha256_file(self.original))
        self.assertIsNone(result["coordinates"])

    def test_changed_original_is_not_presented_as_indexed_original(self):
        self.original.write_bytes(b"changed")
        result = inspect_evidence(self.searcher, "quote-1", self.root)
        self.assertFalse(result["original_matches_index"])
        self.assertIsNone(result["original_url"])

    def test_index_path_traversal_is_rejected(self):
        self.searcher.chunks[0]["source"] = "../outside.pdf"
        with self.assertRaises(ValueError):
            inspect_evidence(self.searcher, "quote-1", self.root)


if __name__ == "__main__":
    unittest.main()
