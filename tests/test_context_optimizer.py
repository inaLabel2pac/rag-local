import unittest

from context_optimizer import CONTEXT_MARKER, ContextBudgetExceeded, budget_report, document_blocks, optimize_payload
from query_router import rerank_budget


class ContextOptimizerTests(unittest.TestCase):
    def payload(self, context=2000):
        return {"messages": [{"role": "system", "content": "System rules"},
                             {"role": "user", "content": "Old question " * 30},
                             {"role": "assistant", "content": "Old answer " * 30},
                             {"role": "user", "content": "Current question " + CONTEXT_MARKER}],
                "format": {"type": "object", "description": "schema" * 10},
                "options": {"num_ctx": context, "num_predict": 400}}

    def test_budget_counts_schema_history_and_output_and_preserves_input(self):
        payload = self.payload()
        result = optimize_payload(payload, [])
        report = budget_report()
        self.assertLessEqual(report["input_with_margin"] + report["reserved_output"], 2000)
        self.assertIn(CONTEXT_MARKER, payload["messages"][-1]["content"])
        self.assertEqual(result["format"], payload["format"])

    def test_history_and_whole_low_priority_blocks_are_removed_not_warning_text(self):
        hits = [{"text": "Внимание: не отключать питание.", "meta": {"source": "a", "page": 1}},
                {"text": "ordinary text " * 50, "meta": {"source": "a", "page": 2}}]
        result = optimize_payload(self.payload(900), document_blocks(hits), safety_tokens=32, min_output=100)
        self.assertIn("не отключать питание", result["messages"][-1]["content"])
        self.assertNotIn("ordinary text", result["messages"][-1]["content"])
        self.assertGreater(budget_report()["dropped_history_messages"], 0)
        self.assertEqual(budget_report()["kept_source_ids"], [1])

    def test_oversized_mandatory_context_fails_instead_of_truncating_warning(self):
        hits = [{"text": "Нельзя " * 200, "meta": {"source": "a", "page": 1}}]
        with self.assertRaises(ContextBudgetExceeded):
            optimize_payload(self.payload(500), document_blocks(hits))

    def test_schema_alone_can_exceed_context(self):
        payload = self.payload(500)
        payload["format"] = {"description": "x" * 2000}
        with self.assertRaises(ContextBudgetExceeded):
            optimize_payload(payload, [])

    def test_rerank_budget_depends_on_requested_mode_without_dropping_top_k(self):
        self.assertEqual(rerank_budget("Какая частота?", "FAST", 3), 3)
        self.assertGreater(rerank_budget("Объясни канал", "BALANCED", 3), 3)
        self.assertGreater(rerank_budget("Как настроить канал?", "DEEP", 3),
                           rerank_budget("Объясни канал", "BALANCED", 3))
        self.assertGreaterEqual(rerank_budget("Какая частота?", "FAST", 7), 7)


if __name__ == "__main__":
    unittest.main()
