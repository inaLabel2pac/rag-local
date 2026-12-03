import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from embedding_cache import embed_texts


class Response:
    status_code = 200

    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


class Session:
    def __init__(self, digest="digest-1", invalid=False):
        self.digest = digest
        self.inputs = []
        self.invalid = invalid

    def get(self, *args, **kwargs):
        return Response({"models": [{"name": "embedding:latest", "digest": self.digest}]})

    def post(self, url, json, timeout):
        self.inputs.extend(json["input"])
        return Response({"embeddings": [[float("nan"), 1] if self.invalid else [1, len(text)]
                                        for text in json["input"]]})


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "cache.sqlite3"
        self.config = SimpleNamespace(OLLAMA_URL="http://127.0.0.1:11434", EMBED_MODEL="embedding",
                                      EMBED_BATCH_SIZE=2, EMBED_INDEX_NUM_GPU=0,
                                      EMBED_INDEX_KEEP_ALIVE="10m", EMBED_TIMEOUT=5)

    def tearDown(self):
        self.temp.cleanup()

    def test_only_new_text_is_sent_to_backend(self):
        session = Session()
        first, _ = embed_texts(["a", "bb"], session, self.path, self.config)
        session.inputs.clear()
        second, info = embed_texts(["bb", "ccc"], session, self.path, self.config)
        self.assertEqual(session.inputs, ["ccc"])
        self.assertEqual(info["reused"], 1)
        self.assertEqual(first[1], second[0])

    def test_model_digest_change_invalidates_cached_vectors(self):
        embed_texts(["a"], Session(), self.path, self.config)
        changed = Session(digest="digest-2")
        _, info = embed_texts(["a"], changed, self.path, self.config)
        self.assertEqual(info["reused"], 0)
        self.assertEqual(changed.inputs, ["a"])

    def test_missing_model_digest_never_reuses_cache(self):
        session = Session(digest=None)
        embed_texts(["a"], session, self.path, self.config)
        _, info = embed_texts(["a"], session, self.path, self.config)
        self.assertEqual(info["reused"], 0)
        self.assertEqual(session.inputs, ["a", "a"])

    def test_nonfinite_embeddings_are_rejected(self):
        with self.assertRaises(RuntimeError):
            embed_texts(["a"], Session(invalid=True), self.path, self.config)


if __name__ == "__main__":
    unittest.main()
