import unittest
from unittest.mock import patch

from applicability import inspect_scope, select_applicable
from rag import ask


class ApplicabilityTests(unittest.TestCase):
    def test_exact_model_and_version_are_required(self):
        meta = {"models": ["C9300-24T"], "versions": ["17.9.4"]}
        self.assertEqual(inspect_scope("Для модели C9300-24T версии 17.9.4", meta)["status"], "matched_explicit_metadata")
        self.assertEqual(inspect_scope("Для модели C9300-24X", meta)["status"], "incompatible")
        self.assertEqual(inspect_scope("Для версии 17.9.5", meta)["status"], "incompatible")

    def test_missing_and_multiversion_metadata_do_not_imply_compatibility(self):
        self.assertEqual(inspect_scope("Для версии 17.9.4", {})["status"], "unknown")
        self.assertEqual(inspect_scope("Для версии 17.9.4", {"versions": ["17.9.4", "17.9.5"]})["status"], "ambiguous")

    def test_incompatible_source_is_not_combined_with_matching_source(self):
        hits = [{"text": "Команда A", "meta": {"technical": {"versions": ["17.9.4"]}}},
                {"text": "Команда B", "meta": {"technical": {"versions": ["17.9.5"]}}}]
        selected, clarification = select_applicable("Для версии 17.9.4", hits, "procedure")
        self.assertIsNone(clarification)
        self.assertEqual([hit["text"] for hit in selected], ["Команда A"])

    def test_comparison_keeps_both_sources_and_explicit_scope_results(self):
        hits = [{"text": "A", "meta": {"technical": {"versions": ["17.9.4"]}}},
                {"text": "B", "meta": {"technical": {"versions": ["17.9.5"]}}}]
        selected, clarification = select_applicable("Сравни версии 17.9.4 и 17.9.5", hits, "comparison")
        self.assertIsNone(clarification)
        self.assertEqual(len(selected), 2)

    def test_unconfirmed_scope_produces_clarification_without_llm(self):
        hit = {"id": "a::0", "text": "Исходный документ", "score": 5,
               "meta": {"source": "a.txt", "technical": {"versions": ["17.9.5"]}}}
        with patch("rag.retrieve_context", return_value=[hit]), patch("rag.extract_evidence") as extract:
            result = ask(object(), "Как настроить канал для версии 17.9.4?")
        extract.assert_not_called()
        self.assertEqual(result["pipeline"], "applicability-clarification")
        self.assertEqual(result["t_llm"], 0)


if __name__ == "__main__":
    unittest.main()
