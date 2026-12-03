import sqlite3
import json
from contextlib import closing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fact_store import FactStore, extract_facts


def snapshot(value="50", digest="a" * 64):
    docs = [{"source": "radio.txt", "sha256": digest, "technical": {"models": ["R1"]}}]
    chunks = [{"id": "radio.txt::0", "source": "radio.txt", "page": 2,
               "section": "Параметры", "text": f"Частота резервного канала составляет {value} МГц."}]
    return docs, chunks


class FactStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "facts.sqlite3"
        self.store = FactStore(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_extracts_literal_value_and_exact_provenance(self):
        docs, chunks = snapshot()
        fact = list(extract_facts(docs, chunks))[0]
        self.assertEqual(fact["value"], "50")
        self.assertEqual(fact["unit"], "МГц")
        self.assertEqual(fact["document_hash"], docs[0]["sha256"])
        self.assertEqual(fact["page"], 2)
        self.assertEqual(chunks[0]["text"][fact["start"]:fact["end"]], fact["quote"])
        self.assertEqual(fact["verification_status"], "quote_verified")
        self.assertEqual(fact["applicability"], docs[0]["technical"])
        self.assertEqual(list(extract_facts(docs, chunks))[0]["id"], fact["id"])

    def test_stale_snapshot_and_disallowed_sources_are_not_returned(self):
        docs, chunks = snapshot()
        self.store.replace(docs, chunks)
        self.assertTrue(self.store.search("частота канала", docs, chunks))
        self.assertFalse(self.store.search("частота канала", docs, chunks, sources=["other.txt"]))
        changed_docs, changed_chunks = snapshot("60", "b" * 64)
        self.assertFalse(self.store.search("частота канала", changed_docs, changed_chunks))

    def test_replacement_removes_deleted_and_changed_facts(self):
        self.store.replace(*snapshot())
        docs, chunks = snapshot("60", "b" * 64)
        self.store.replace(docs, chunks)
        values = self.store.search("частота канала", docs, chunks)
        self.assertEqual([fact["value"] for fact in values], ["60"])
        self.store.replace([], [])
        self.assertFalse(self.store.search("частота канала", docs, chunks))

    def test_transaction_rolls_back_if_extraction_fails(self):
        docs, chunks = snapshot()
        self.store.replace(docs, chunks)
        with patch("fact_store.extract_facts", side_effect=ValueError("bad source")):
            with self.assertRaises(ValueError):
                self.store.replace(*snapshot("60"))
        self.assertEqual(self.store.search("частота канала", docs, chunks)[0]["value"], "50")

    def test_tampered_quote_is_rejected(self):
        docs, chunks = snapshot()
        self.store.replace(docs, chunks)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE facts SET payload = replace(payload, '50', '99')")
        self.assertFalse(self.store.search("частота канала", docs, chunks))

    def test_missing_database_does_not_create_file(self):
        self.assertFalse(self.store.search("частота", *snapshot()))
        self.assertFalse(self.path.exists())

    def test_tampered_value_cannot_hide_behind_valid_quote(self):
        docs, chunks = snapshot()
        self.store.replace(docs, chunks)
        with closing(sqlite3.connect(self.path)) as db, db:
            payload = json.loads(db.execute("SELECT payload FROM facts").fetchone()[0])
            payload["value"] = "99"
            db.execute("UPDATE facts SET payload = ?", (json.dumps(payload),))
        self.assertFalse(self.store.search("частота канала", docs, chunks))

    def test_searcher_uses_only_snapshot_matched_candidates(self):
        import config
        from rag import Searcher, retrieve_fact_context
        docs, chunks = snapshot()
        index = self.path.parent / "chunks.json"
        index.write_text(json.dumps({"documents": docs, "chunks": chunks}), encoding="utf-8")
        self.store.replace(docs, chunks)
        with patch.object(config, "CHUNKS_FILE", index):
            searcher = Searcher(mode="bm25")
        hits = retrieve_fact_context(searcher, "частота резервного канала")
        self.assertEqual(hits[0]["fact_evidence"][0]["value"], "50")
        self.assertFalse(retrieve_fact_context(searcher, "частота резервного канала", ["denied.txt"]))
        self.store.replace(*snapshot("60"))
        self.assertFalse(retrieve_fact_context(searcher, "частота резервного канала"))


if __name__ == "__main__":
    unittest.main()
