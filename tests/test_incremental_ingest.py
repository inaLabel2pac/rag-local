import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from ingest import build_index


TEXT_A = "Документ содержит достаточно длинный текст для тестирования повторной индексации. " * 3
TEXT_B = "Другой документ также содержит достаточно длинный текст для обработки индекса. " * 3
TEXT_A_CHANGED = "Обновлённое содержимое документа стало достаточно длинным для корректной индексации. " * 3


class IncrementalIngestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.docs = root / "docs"
        self.index = root / "index"
        self.docs.mkdir()
        self.index.mkdir()
        self.paths = {
            "DOCS_DIR": config.DOCS_DIR,
            "INDEX_DIR": config.INDEX_DIR,
            "CHUNKS_FILE": config.CHUNKS_FILE,
            "SEARCH_MODE": config.SEARCH_MODE,
            "CHUNK_MAX_CHARS": config.CHUNK_MAX_CHARS,
        }
        config.DOCS_DIR = self.docs
        config.INDEX_DIR = self.index
        config.CHUNKS_FILE = self.index / "chunks.json"
        config.SEARCH_MODE = "bm25"

    def tearDown(self):
        for name, value in self.paths.items():
            setattr(config, name, value)
        self.temp.cleanup()

    def test_second_index_reuses_chunks_for_unchanged_files(self):
        (self.docs / "a.txt").write_text(TEXT_A, encoding="utf-8")
        (self.docs / "b.txt").write_text(TEXT_B, encoding="utf-8")
        with patch("ingest.read_any", side_effect=lambda path: [(1, path.read_text(encoding="utf-8"))]) as reader:
            first = build_index(progress=lambda _: None)
            self.assertEqual(reader.call_count, 2)
            reader.reset_mock()
            second = build_index(progress=lambda _: None)
        self.assertEqual(reader.call_count, 0)
        self.assertEqual(first["chunks"], second["chunks"])
        data = json.loads(config.CHUNKS_FILE.read_text(encoding="utf-8"))
        self.assertEqual({doc["source"] for doc in data["documents"]}, {"a.txt", "b.txt"})

    def test_only_changed_document_is_reparsed(self):
        a = self.docs / "a.txt"
        b = self.docs / "b.txt"
        a.write_text(TEXT_A, encoding="utf-8")
        b.write_text(TEXT_B, encoding="utf-8")
        with patch("ingest.read_any", side_effect=lambda path: [(1, path.read_text(encoding="utf-8"))]) as reader:
            build_index(progress=lambda _: None)
            reader.reset_mock()
            a.write_text(TEXT_A_CHANGED, encoding="utf-8")
            build_index(progress=lambda _: None)
        self.assertEqual(reader.call_count, 1)
        self.assertEqual(reader.call_args.args[0].name, "a.txt")

    def test_removed_documents_are_not_copied_into_new_index(self):
        a = self.docs / "a.txt"
        b = self.docs / "b.txt"
        a.write_text(TEXT_A, encoding="utf-8")
        b.write_text(TEXT_B, encoding="utf-8")
        with patch("ingest.read_any", side_effect=lambda path: [(1, path.read_text(encoding="utf-8"))]):
            build_index(progress=lambda _: None)
            b.unlink()
            build_index(progress=lambda _: None)
        data = json.loads(config.CHUNKS_FILE.read_text(encoding="utf-8"))
        self.assertEqual({doc["source"] for doc in data["documents"]}, {"a.txt"})
        self.assertTrue(all(chunk["source"] == "a.txt" for chunk in data["chunks"]))

    def test_chunking_configuration_change_invalidates_reuse(self):
        (self.docs / "a.txt").write_text(TEXT_A, encoding="utf-8")
        original_max_chars = config.CHUNK_MAX_CHARS
        with patch("ingest.read_any", side_effect=lambda path: [(1, path.read_text(encoding="utf-8"))]) as reader:
            build_index(progress=lambda _: None)
            reader.reset_mock()
            config.CHUNK_MAX_CHARS = original_max_chars + 50
            build_index(progress=lambda _: None)
        self.assertEqual(reader.call_count, 1)

    def test_malformed_cached_chunks_are_reparsed(self):
        source = self.docs / "a.txt"
        source.write_text(TEXT_A, encoding="utf-8")
        with patch("ingest.read_any", side_effect=lambda path: [(1, path.read_text(encoding="utf-8"))]) as reader:
            build_index(progress=lambda _: None)
            reader.reset_mock()
            data = json.loads(config.CHUNKS_FILE.read_text(encoding="utf-8"))
            data["chunks"][0].pop("text")
            config.CHUNKS_FILE.write_text(json.dumps(data), encoding="utf-8")
            build_index(progress=lambda _: None)
        self.assertEqual(reader.call_count, 1)

    def test_embedding_failure_preserves_previous_text_index(self):
        source = self.docs / "a.txt"
        source.write_text(TEXT_A, encoding="utf-8")
        build_index(progress=lambda _: None)
        before = config.CHUNKS_FILE.read_bytes()
        source.write_text(TEXT_A_CHANGED, encoding="utf-8")
        config.SEARCH_MODE = "hybrid"
        with patch("ingest.build_vectors", side_effect=RuntimeError("backend unavailable")):
            with self.assertRaises(RuntimeError):
                build_index(progress=lambda _: None)
        self.assertEqual(config.CHUNKS_FILE.read_bytes(), before)
        self.assertEqual(list(self.index.glob("chunks-*.tmp")), [])



if __name__ == "__main__":
    unittest.main()
