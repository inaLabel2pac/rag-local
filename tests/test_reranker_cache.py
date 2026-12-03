import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import config
import reranker


class Model:
    def __init__(self, invalid=False):
        self.calls = []
        self.invalid = invalid

    def rerank(self, question, passages):
        self.calls.append((question, passages))
        return [float("nan") if self.invalid else float(len(passage)) for passage in passages]


def hit(text, source="manual.txt"):
    return {"text": text, "meta": {"source": source, "section": ""}}


class RerankerCacheTests(unittest.TestCase):
    def setUp(self):
        reranker._SCORE_CACHE.clear()

    def test_overlapping_candidates_only_compute_missing_pairs(self):
        model = Model()
        first = reranker.rerank_hits("вопрос", [hit("a"), hit("long")], 2, model=model)
        second = reranker.rerank_hits("вопрос", [hit("long"), hit("new")], 2, model=model)
        self.assertEqual(model.calls, [("вопрос", ["a", "long"]), ("вопрос", ["new"])])
        self.assertEqual(first[0]["text"], second[0]["text"])
        self.assertEqual(second[0]["retrieval_rank"], 1)

    def test_scores_do_not_cache_old_metadata_or_source_scope(self):
        model = Model()
        reranker.rerank_hits("вопрос", [hit("a", "old.txt"), hit("b", "old.txt")], 2, model=model)
        result = reranker.rerank_hits("вопрос", [hit("a", "new.txt"), hit("b", "new.txt")], 2, model=model)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual({row["meta"]["source"] for row in result}, {"new.txt"})

    def test_model_and_question_are_part_of_identity(self):
        model, other = Model(), Model()
        hits = [hit("a"), hit("b")]
        reranker.rerank_hits("50 mW", hits, 2, model=model)
        reranker.rerank_hits("50 MW", hits, 2, model=model)
        reranker.rerank_hits("50 mW", hits, 2, model=other)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(len(other.calls), 1)

    def test_nonfinite_or_incomplete_scores_are_not_cached(self):
        model = Model(invalid=True)
        hits = [hit("a"), hit("b")]
        with self.assertRaises(RuntimeError):
            reranker.rerank_hits("вопрос", hits, 2, model=model)
        self.assertEqual(reranker.reranker_cache_info()["size"], 0)
        model.invalid = False
        self.assertEqual(len(reranker.rerank_hits("вопрос", hits, 2, model=model)), 2)

    def test_capacity_is_bounded_and_can_be_disabled(self):
        model = Model()
        with patch.object(config, "RERANK_SCORE_CACHE_SIZE", 1):
            reranker.rerank_hits("вопрос", [hit("a"), hit("b")], 2, model=model)
        self.assertEqual(reranker.reranker_cache_info()["size"], 1)
        with patch.object(config, "RERANK_SCORE_CACHE_SIZE", 0):
            reranker.rerank_hits("вопрос", [hit("a"), hit("b")], 2, model=model)
        self.assertEqual(reranker.reranker_cache_info()["size"], 0)

    def test_incomplete_batch_is_rejected_without_caching(self):
        model = Mock()
        model.rerank.return_value = [1]
        with self.assertRaises(RuntimeError):
            reranker.rerank_hits("вопрос", [hit("a"), hit("b")], 2, model=model)
        self.assertEqual(reranker.reranker_cache_info()["size"], 0)
        self.assertEqual(reranker.reranker_cache_info()["in_flight"], 0)

    def test_loader_reloads_on_configuration_change_without_network(self):
        first, second = Model(), Model()
        factory = Mock(side_effect=[first, second])
        module = SimpleNamespace(TextCrossEncoder=factory)
        with patch.dict("sys.modules", {"fastembed.rerank.cross_encoder": module}), \
             patch("reranker._register_model"), patch("reranker._MODEL", None), \
             patch("reranker._MODEL_CONFIG", None):
            self.assertIs(reranker.load_reranker(), first)
            self.assertIs(reranker.load_reranker(), first)
            with patch.object(config, "RERANK_MODEL", "another-local-model"):
                self.assertIs(reranker.load_reranker(), second)
        self.assertEqual(factory.call_count, 2)
        self.assertTrue(all(call.kwargs["local_files_only"] for call in factory.call_args_list))


if __name__ == "__main__":
    unittest.main()
