import unittest
from types import SimpleNamespace
from unittest.mock import patch

import config
from rag import _verified_answer_cache_key


class AnswerCacheKeyTests(unittest.TestCase):
    def setUp(self):
        self.searcher = SimpleNamespace(_corpus_cache_id="snapshot", mode="bm25")
        profile = SimpleNamespace(name="CPU_BALANCED", context_tokens=4096, generation_tokens=3000)
        self.profile_patch = patch.object(config, "get_runtime_profile", return_value=profile)
        self.profile_patch.start()

    def tearDown(self):
        self.profile_patch.stop()

    def key(self, question="вопрос", mode=("AUTO", "FAST")):
        return _verified_answer_cache_key(self.searcher, question, [], None, mode)

    def test_case_and_command_whitespace_are_preserved(self):
        self.assertNotEqual(self.key("Какая мощность 50 mW?"), self.key("Какая мощность 50 MW?"))
        self.assertNotEqual(self.key("show\nstatus"), self.key("show status"))

    def test_reranker_input_budget_invalidates_answer_cache(self):
        before = self.key()
        with patch.object(config, "RERANK_MAX_CHARS", config.RERANK_MAX_CHARS + 1):
            self.assertNotEqual(self.key(), before)
        self.assertEqual(self.key(), before)

    def test_requested_and_effective_modes_are_both_in_key(self):
        self.assertNotEqual(self.key(mode=("AUTO", "FAST")), self.key(mode=("FAST", "FAST")))


if __name__ == "__main__":
    unittest.main()
