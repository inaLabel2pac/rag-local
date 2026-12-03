import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests

import config
from rag import DenseBackendUnavailable, Searcher


class Response:
    status_code = 200

    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


class Session:
    def __init__(self):
        self.digest = "digest-one"
        self.vector = [1.0, 0.0]
        self.posts = []
        self.offline = False
        self.closed = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed += 1

    def get(self, *args, **kwargs):
        if self.offline:
            raise requests.exceptions.ConnectionError("offline")
        return Response({"models": [{"name": config.EMBED_MODEL, "digest": self.digest}]})

    def post(self, url, json, **kwargs):
        self.posts.append(json["input"])
        if self.offline:
            raise requests.exceptions.ConnectionError("offline")
        return Response({"embeddings": [self.vector]})


class QueryEmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        index = Path(self.temp.name) / "chunks.json"
        index.write_text(json.dumps({"chunks": [
            {"id": "a::0", "source": "a.txt", "page": 1, "section": "", "text": "Канал A"},
            {"id": "b::0", "source": "b.txt", "page": 1, "section": "", "text": "Канал B"},
        ]}), encoding="utf-8")
        with patch.object(config, "CHUNKS_FILE", index):
            self.searcher = Searcher(mode="bm25")
        self.searcher.vectors = np.eye(2, dtype=np.float32)
        self.searcher.vector_meta = {"model_digest": "digest-one"}
        self.session = Session()
        self.session_patch = patch("rag._session", return_value=self.session)
        self.session_patch.start()

    def tearDown(self):
        self.session_patch.stop()
        self.temp.cleanup()

    def test_identical_query_reuses_vector_and_source_scope_is_still_checked(self):
        self.assertEqual(self.searcher._vector_order("частота", 2)[0], [0])
        self.assertEqual(self.searcher._vector_order("частота", 2, sources=["b.txt"])[0], [])
        self.assertEqual(self.session.posts, ["частота"])
        self.assertEqual(self.searcher.query_embedding_cache_info()["hits"], 1)
        self.assertEqual(self.session.closed, 2)

    def test_changed_model_digest_fails_closed_even_after_cache_hit(self):
        self.searcher._query_embedding("частота")
        self.session.digest = "new-digest"
        with self.assertRaisesRegex(RuntimeError, "Digest"):
            self.searcher._query_embedding("частота")
        self.assertEqual(len(self.session.posts), 1)

    def test_missing_digest_does_not_read_or_write_cache(self):
        self.session.digest = None
        self.searcher._query_embedding("частота")
        self.searcher._query_embedding("частота")
        self.assertEqual(len(self.session.posts), 2)
        self.assertEqual(self.searcher.query_embedding_cache_info()["size"], 0)

    def test_changed_configured_model_does_not_reuse_index_or_query_cache(self):
        self.searcher.vector_meta["model"] = config.EMBED_MODEL
        self.searcher._query_embedding("частота")
        with patch.object(config, "EMBED_MODEL", "another-embedding-model"):
            with self.assertRaises(RuntimeError):
                self.searcher._query_embedding("частота")
        self.assertEqual(len(self.session.posts), 1)

    def test_cached_vector_does_not_mask_backend_failure(self):
        self.searcher._query_embedding("частота")
        self.session.offline = True
        with self.assertRaises(DenseBackendUnavailable):
            self.searcher._query_embedding("частота")

    def test_invalid_vectors_are_rejected_and_not_cached(self):
        for vector in ([0, 0], [float("nan"), 1], [float("inf"), 1], [1]):
            self.session.vector = vector
            with self.subTest(vector=vector), self.assertRaises(RuntimeError):
                self.searcher._query_embedding("частота")
        self.assertEqual(self.searcher.query_embedding_cache_info()["size"], 0)
        self.session.vector = [1, 0]
        self.searcher._query_embedding("частота")
        self.assertEqual(self.searcher.query_embedding_cache_info()["size"], 1)

    def test_results_are_copies_and_question_case_is_not_normalized(self):
        result = self.searcher._query_embedding("50 mW")
        result[0] = 999
        self.assertEqual(self.searcher._query_embedding("50 mW")[0], 1)
        self.searcher._query_embedding("50 MW")
        self.assertEqual(len(self.session.posts), 2)

    def test_eviction_and_disabled_cache_are_supported(self):
        with patch.object(config, "EMBED_QUERY_CACHE_SIZE", 1):
            for question in ("a", "b", "a"):
                self.searcher._query_embedding(question)
        self.assertEqual(len(self.session.posts), 3)
        self.assertEqual(self.searcher.query_embedding_cache_info()["size"], 1)
        with patch.object(config, "EMBED_QUERY_CACHE_SIZE", 0):
            self.searcher._query_embedding("a")
        self.assertEqual(self.searcher.query_embedding_cache_info()["size"], 0)


if __name__ == "__main__":
    unittest.main()
