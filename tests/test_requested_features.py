import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from adaptive_retrieval import retrieve_missing
from applicability import inspect_scope
from answer_verification import verify_display
from fact_store import FactStore, extract_facts
from symbolic_verifier import constraints_supported, temporal_metadata
from visual_answers import derived_visuals, render_visual_answer, validate_visual_answer


class KnowledgeExpansionTests(unittest.TestCase):
    def test_commands_definitions_steps_and_tables_are_literal_and_searchable(self):
        text = "Канал — среда передачи.\n1. Проверьте соединение.\nshow interfaces\nПараметр | Значение\n--- | ---\nЧастота | 50 МГц"
        docs = [{"source": "manual.txt", "sha256": "a" * 64}]
        chunks = [{"id": "m::0", "source": "manual.txt", "page": 1, "section": "Канал", "text": text}]
        facts = list(extract_facts(docs, chunks))
        self.assertTrue({"command", "definition", "procedure_step", "table", "parameter"}.issubset({fact["kind"] for fact in facts}))
        for fact in facts:
            self.assertEqual(text[fact["start"]:fact["end"]], fact["quote"])
        with tempfile.TemporaryDirectory() as directory:
            store = FactStore(Path(directory) / "facts.sqlite3")
            store.replace(docs, chunks)
            self.assertTrue(any(fact["kind"] == "command" for fact in store.search("show interfaces", docs, chunks)))


class AdaptiveGapTests(unittest.TestCase):
    def test_gap_search_is_bounded_deduplicated_and_keeps_scope(self):
        class Searcher:
            def __init__(self): self.calls = []
            def search(self, query, **kwargs):
                self.calls.append(kwargs)
                return [{"id": "old", "text": "old", "meta": {}},
                        {"id": "new", "text": "new", "meta": {}}]
        searcher = Searcher()
        hits, report = retrieve_missing(searcher, "Объясни канал", ["проверка", "условия", "третий пробел"],
                                        [{"id": "old", "text": "old", "meta": {}}], ["a.txt"])
        self.assertEqual([hit["id"] for hit in hits], ["old", "new"])
        self.assertLessEqual(len(searcher.calls), 2)
        self.assertTrue(all(call["lexical_only"] and call["sources"] == ["a.txt"] for call in searcher.calls))
        self.assertEqual(report["added"], 1)

    def test_disabled_gap_budget_does_not_search(self):
        from unittest.mock import Mock
        searcher = Mock()
        with patch.object(config, "ADAPTIVE_RETRIEVAL_MAX_QUERIES", 0):
            retrieve_missing(searcher, "вопрос", ["условия"], [], ["a"])
        searcher.search.assert_not_called()

    def test_second_pass_keeps_verified_first_pass_when_no_new_claim_is_found(self):
        from rag import ask
        first = {"id": "first", "text": "Канал передаёт данные по резервному соединению.", "score": 4, "meta": {"source": "a"}}
        second = {"id": "second", "text": "Проверка соединения описана отдельно.", "score": 3, "meta": {"source": "a"}}
        evidence = {"answer_type": "explanation", "evidence": [
            {"claim": first["text"], "quote": first["text"], "source_id": 1,
             "kind": "fact", "label": "", "value": "", "command": ""}], "missing_information": ["Проверка"], "conflicts": []}
        empty = {"answer_type": "explanation", "evidence": [], "missing_information": ["Проверка"], "conflicts": []}
        with patch("rag.retrieve_context", return_value=[first]), patch("rag.extract_evidence", side_effect=[evidence, empty]) as extract, \
             patch("adaptive_retrieval.retrieve_missing", return_value=([first, second], {"added": 1})):
            result = ask(object(), "Объясни работу канала")
        self.assertEqual(extract.call_count, 2)
        self.assertIn(first["text"], result["answer"])
        self.assertEqual(result["retrieval_rounds"][0]["added"], 1)


class SymbolicExtendedTests(unittest.TestCase):
    def test_signs_si_prefixes_and_range_order_are_not_interchangeable(self):
        self.assertFalse(constraints_supported("-5 В", "+5 В"))
        self.assertFalse(constraints_supported("50 MW", "50 mW"))
        self.assertTrue(constraints_supported("от -5 до +10 °C", "от -5 до 10 °C"))
        self.assertFalse(constraints_supported("от 10 до -5 °C", "от -5 до 10 °C"))
        self.assertFalse(constraints_supported("10 °C", "от -5 до 10 °C"))

    def test_comparisons_and_conditions_cannot_be_dropped(self):
        self.assertFalse(constraints_supported("не менее 5 В", "не более 5 В"))
        self.assertFalse(constraints_supported("5 В", "не более 5 В"))
        self.assertFalse(constraints_supported("Канал работает", "Если резерв включён, канал работает"))

    def test_effective_dates_and_revisions_are_explicit(self):
        metadata = temporal_metadata("Редакция 2.1; действует с 01.01.2025; действует до 31.12.2025")
        self.assertEqual(inspect_scope("на дату 01.06.2025 редакции 2.1", metadata)["status"], "matched_explicit_metadata")
        self.assertEqual(inspect_scope("на дату 01.06.2026", metadata)["status"], "incompatible")
        self.assertEqual(inspect_scope("на дату 01.06.2025", {})["status"], "unknown")


class FinalVerificationTests(unittest.TestCase):
    def test_verified_answer_cache_does_not_repeat_nli_for_unchanged_rules_and_corpus(self):
        from rag import Searcher, ask
        from types import SimpleNamespace
        quote = "Частота резервного канала составляет 50 МГц."
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunks.json"
            path.write_text(json.dumps({"chunks": [{"id": "a", "source": "a.txt", "page": 1,
                                                    "section": "", "text": quote}]}), encoding="utf-8")
            with patch.object(config, "CHUNKS_FILE", path):
                searcher = Searcher(mode="bm25")
            hit = {"id": "a", "text": quote, "score": 8, "meta": {"source": "a.txt", "page": 1}}
            with patch.object(config, "NLI_MODEL_DIR", "local-model"), \
                 patch.object(config, "get_runtime_profile", return_value=SimpleNamespace(name="CPU_BALANCED", context_tokens=4096, generation_tokens=3000)), \
                 patch("answer_verification.verify_claim", return_value={"status": "entailment"}) as verify:
                with patch("rag.retrieve_context", return_value=[hit]):
                    ask(searcher, "Какая частота резервного канала?")
                calls = verify.call_count
                with patch("rag.retrieve_context", side_effect=AssertionError("cache should skip retrieval")):
                    result = ask(searcher, "Какая частота резервного канала?")
                self.assertEqual(verify.call_count, calls)
                self.assertTrue(result["verification"]["cached"])

    def result(self):
        quote = "Если резерв включён, канал работает при напряжении 5 В."
        return {"hits": [{"text": quote, "meta": {"source": "a"}}],
                "structured": {"answer_type": "fact", "title": "Неверная частота 100 GHz",
                               "direct_answer": {"text": "Канал работает при напряжении 50 В.", "source_ids": [1], "evidence_quote": quote},
                               "sections": [], "tables": [{"heading": "Выдумано", "columns": ["Параметр", "Значение"],
                                  "rows": [["Частота", "100 GHz"]], "source_ids": [1]}],
                               "missing_information": ["В документе отсутствует всё"], "warnings": []}}

    def test_unsupported_title_direct_answer_table_and_absence_claim_are_not_displayed(self):
        result = verify_display(self.result())
        self.assertNotIn("100 GHz", result["answer"])
        self.assertNotIn("50 В", result["answer"])
        self.assertIn("Если резерв включён", result["answer"])
        self.assertNotIn("отсутствует всё", result["answer"])
        self.assertEqual(result["verification"]["removed_rows"], 1)

    def test_nli_checks_title_direct_and_table_but_neutral_does_not_become_entailment(self):
        with patch.object(config, "NLI_MODEL_DIR", "local-model"), \
             patch("answer_verification.verify_claim", return_value={"status": "neutral"}) as verify:
            result = verify_display(self.result())
        self.assertGreaterEqual(verify.call_count, 3)
        self.assertNotIn("entailment", result["verification"]["decisions"])


class ProvenanceVisualTests(unittest.TestCase):
    def test_literal_table_can_produce_chart_even_without_llm(self):
        from rag import ask, verified_source_fallback
        hit = {"id": "table", "text": "Параметр|Значение\n---|---\nA|5 В\nB|10 В", "meta": {"source": "a"}}
        initial = {"answer": "", "structured": verified_source_fallback([hit]), "hits": [hit],
                   "pipeline": "verified-source-fallback", "t_retrieve": 0, "t_llm": 0}
        with patch("rag._ask", return_value=initial):
            result = ask(object(), "Построй график")
        self.assertTrue(any(block["type"] == "bar_chart" for block in result["visual_answer"]["blocks"]))

    def test_chart_requires_same_line_evidence_for_every_point(self):
        structured = {"tables": [{"rows": [["A", "5 В"], ["B", "10 В"]], "source_ids": [1]}]}
        hits = [{"text": "A | 5 В\nB | 10 В"}]
        blocks = derived_visuals("Построй график", structured, hits)
        self.assertEqual(blocks[0]["type"], "bar_chart")
        data = {"schema_version": 1, "answer_type": "fact", "title": "x", "blocks": blocks}
        self.assertIn("5.0", render_visual_answer(data, 1))
        self.assertEqual(derived_visuals("График", structured, [{"text": "A\n5 В\nB\n10 В"}]), [])

    def test_arbitrary_chart_code_and_unbacked_nodes_are_rejected(self):
        for block in ({"type": "bar_chart", "title": "x", "unit": "В", "points": [{"label": "x", "value": float("nan"), "evidence_ids": [1]}]},
                      {"type": "flow", "derived_display_order": False, "steps": [{"text": "x", "evidence_ids": [1]}]}):
            with self.assertRaises(ValueError):
                validate_visual_answer({"schema_version": 1, "answer_type": "fact", "title": "x", "blocks": [block]}, 1)


if __name__ == "__main__":
    unittest.main()
