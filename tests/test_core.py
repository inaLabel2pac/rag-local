import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from chunking import make_chunks, tokenize
from ingest import _HTMLText, extract_technical_metadata
from rag import (Searcher, _chat_json, _numbers_supported_with_question,
                 _retrieval_question, extract_evidence, is_learning_plan_request,
                 is_overview_request, is_quiz_request,
                 plan_retrieval_queries, quiz_question_count, select_overview_context,
                 select_quiz_context,
                 validate_generated_answer, validate_learning_plan, validate_quiz,
                 verified_source_fallback)
from reranker import rerank_hits


class ChunkingTests(unittest.TestCase):
    def test_preserves_command_lines_and_adds_overlap(self):
        text = ("# Настройка\nconfigure terminal\ninterface GigabitEthernet0/1\n"
                "description uplink to core switch\nswitchport mode trunk\nend\n"
                "Проверка выполняется командой show interfaces trunk.")
        chunks = make_chunks([(7, text)], max_chars=95, min_chars=20, overlap_chars=24)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(any("configure terminal\ninterface" in c["text"] for c in chunks))
        self.assertTrue(all(c["page"] == 7 for c in chunks))

    def test_russian_tokenization_normalizes_forms(self):
        self.assertIn("отпуск", tokenize("Оформление отпуска и отпуском"))

    def test_short_intro_is_not_left_as_micro_chunk(self):
        chunks = make_chunks([(1, "Краткий заголовок\n" + "параметр " * 35)],
                             max_chars=120, min_chars=40, overlap_chars=20)
        self.assertGreaterEqual(len(chunks[0]["text"]), 40)

    def test_heading_hierarchy_is_preserved(self):
        text = ("# Глава 1\n" + "Введение " * 12 + "\n"
                "## Настройка интерфейса\n" + "Команда настройки интерфейса. " * 8)
        chunks = make_chunks([(1, text)], max_chars=260, min_chars=70, overlap_chars=0)
        paths = [chunk["section_path"] for chunk in chunks]
        self.assertIn(["Глава 1", "Настройка интерфейса"], paths)


class ExtractionTests(unittest.TestCase):
    def test_html_extraction_ignores_markup(self):
        parser = _HTMLText()
        parser.feed("<h1>Раздел</h1><p>Полезный <b>текст</b></p>")
        result = "".join(parser.parts)
        self.assertIn("Раздел", result)
        self.assertIn("Полезный текст", result)
        self.assertNotIn("<b>", result)

    def test_explicit_technical_metadata_is_extracted(self):
        metadata = extract_technical_metadata(
            "Cisco_Catalyst.docx",
            [(1, "Vendor Cisco. Model C9300-24T. IOS XE version 17.9.4.")])
        self.assertIn("Cisco", metadata["vendors"])
        self.assertIn("C9300-24T", metadata["models"])
        self.assertIn("17.9.4", metadata["versions"])


class RetrievalTests(unittest.TestCase):
    def test_source_filter(self):
        old_file = config.CHUNKS_FILE
        with tempfile.TemporaryDirectory() as td:
            index = Path(td) / "chunks.json"
            index.write_text(json.dumps({"built": "now", "chunks": [
                {"id": "a::0", "source": "a.txt", "page": 1, "section": "",
                 "text": "Настройка маршрутизатора и сетевого интерфейса."},
                {"id": "b::0", "source": "b.txt", "page": 1, "section": "",
                 "text": "Настройка маршрутизатора и таблицы маршрутизации."},
            ]}, ensure_ascii=False), encoding="utf-8")
            try:
                config.CHUNKS_FILE = index
                searcher = Searcher(mode="bm25")
                hits = searcher.search("настройка маршрутизатора", sources=["b.txt"])
            finally:
                config.CHUNKS_FILE = old_file
        self.assertTrue(hits)
        self.assertEqual({h["meta"]["source"] for h in hits}, {"b.txt"})

    def test_followup_uses_previous_user_question(self):
        history = [{"role": "user", "content": "Как настроить интерфейс?"},
                   {"role": "assistant", "content": "Ответ"}]
        query = _retrieval_question("А как проверить?", history)
        self.assertIn("настроить интерфейс", query.lower())
        self.assertIn("как проверить", query.lower())

    def test_validator_removes_unsupported_numbers_and_commands(self):
        hits = [{"text": "Скорость интерфейса 2048 кбит/с. Проверка: show e1 status.",
                 "meta": {"source": "manual.txt", "page": 1, "section": ""}}]
        answer = ("Скорость составляет 2048 кбит/с [1].\n"
                  "Выдуманная скорость 999 кбит/с [1].\n"
                  "```\nshow e1 status\n```\n"
                  "```\nbad invented command\n```")
        cleaned = validate_generated_answer(answer, hits)
        self.assertIn("2048", cleaned)
        self.assertNotIn("999", cleaned)
        self.assertIn("show e1 status", cleaned)
        self.assertNotIn("bad invented", cleaned)

    def test_cross_encoder_reranker_reorders_candidates(self):
        class FakeModel:
            def rerank(self, _question, _passages):
                return [-2.0, 4.0, 0.5]

        hits = [{"id": str(i), "text": text,
                 "meta": {"source": "manual.txt", "page": 1, "section": ""}}
                for i, text in enumerate(("слабый", "точный", "средний"))]
        ranked = rerank_hits("вопрос", hits, 2, model=FakeModel())
        self.assertEqual([item["text"] for item in ranked], ["точный", "средний"])
        self.assertEqual(ranked[0]["retrieval_rank"], 2)

    def test_question_number_can_fill_documented_template(self):
        hits = [{"text": "Адрес имеет вид 192.168.№РМ.10",
                 "meta": {"source": "manual.txt", "page": 1, "section": ""}}]
        self.assertTrue(_numbers_supported_with_question(
            "Для РМ 5 адрес 192.168.5.10", [1], hits, "Настрой рабочее место № 5"))
        self.assertFalse(_numbers_supported_with_question(
            "Шлюз 192.168.4.10", [1], hits, "Настрой рабочее место № 5"))

    def test_full_information_request_covers_entire_named_document(self):
        searcher = object.__new__(Searcher)
        searcher.chunks = [
            {"id": f"e1::{i}", "source": "Структура потока E1.docx", "page": i + 1,
             "section": f"Раздел {i + 1}", "text": f"Сведения E1, часть {i + 1}"}
            for i in range(6)
        ]
        question = "Дай полную информацию по е1 для подготовки к опросу"
        self.assertTrue(is_overview_request(question))
        hits = select_overview_context(searcher, question, limit=10)
        self.assertEqual(len(hits), 6)
        self.assertEqual([hit["id"] for hit in hits], [f"e1::{i}" for i in range(6)])

    def test_preparation_phrase_is_overview_request(self):
        self.assertTrue(is_overview_request("Нужна подготовка к опросу по документу"))

    def test_query_plan_covers_procedure_and_verification(self):
        queries = plan_retrieval_queries("Как подробно настроить интерфейс E1?")
        self.assertGreaterEqual(len(queries), 4)
        self.assertTrue(any("команды" in query for query in queries))
        self.assertTrue(any("проверка" in query for query in queries))

    def test_hierarchical_search_collects_multiple_sections(self):
        old_file, old_rerank = config.CHUNKS_FILE, config.RERANK_ENABLED
        with tempfile.TemporaryDirectory() as td:
            index = Path(td) / "chunks.json"
            chunks = [
                {"id": "e1::0", "source": "E1.md", "page": 1,
                 "section": "Общие сведения", "section_path": ["E1", "Общие сведения"],
                 "text": "Интерфейс E1 используется для цифровой передачи данных."},
                {"id": "e1::1", "source": "E1.md", "page": 2,
                 "section": "Требования", "section_path": ["E1", "Требования"],
                 "text": "Для настройки E1 требуется проверить тип линии и сопротивление."},
                {"id": "e1::2", "source": "E1.md", "page": 3,
                 "section": "Настройка", "section_path": ["E1", "Настройка"],
                 "text": "Настройка E1 выполняется последовательными командами интерфейса."},
                {"id": "e1::3", "source": "E1.md", "page": 4,
                 "section": "Проверка", "section_path": ["E1", "Проверка"],
                 "text": "После настройки E1 выполняется проверка состояния и ошибок."},
                {"id": "e1::4", "source": "E1.md", "page": 5,
                 "section": "Предупреждения", "section_path": ["E1", "Предупреждения"],
                 "text": "Перед изменением E1 сохраните конфигурацию для отката."},
            ]
            index.write_text(json.dumps({"built": "now", "chunks": chunks}, ensure_ascii=False),
                             encoding="utf-8")
            try:
                config.CHUNKS_FILE = index
                config.RERANK_ENABLED = False
                searcher = Searcher(mode="bm25")
                hits = searcher.search_hierarchical(
                    "Как подробно настроить интерфейс E1?", sources=["E1.md"], k=8)
            finally:
                config.CHUNKS_FILE, config.RERANK_ENABLED = old_file, old_rerank
        sections = {hit["meta"]["section"] for hit in hits}
        self.assertIn("Настройка", sections)
        self.assertIn("Проверка", sections)
        self.assertGreaterEqual(len(sections), 3)


class StructuredJsonTests(unittest.TestCase):
    def test_invalid_json_is_retried_with_larger_budget(self):
        class Response:
            status_code = 200
            text = ""

            def __init__(self, content, done_reason):
                self.data = {"message": {"content": content}, "done_reason": done_reason}

            def json(self):
                return self.data

        class Session:
            def __init__(self):
                self.responses = [Response('{"broken":', "length"),
                                  Response('{"ok": true}', "stop")]
                self.payloads = []

            def post(self, _url, json, timeout):
                self.payloads.append(json)
                return self.responses.pop(0)

        session = Session()
        with patch("rag._session", return_value=session):
            result = _chat_json([{"role": "user", "content": "Запрос"}],
                                {"type": "object"}, num_predict=100, attempts=2)
        self.assertEqual(result, {"ok": True})
        self.assertEqual(len(session.payloads), 2)
        self.assertEqual(session.payloads[1]["options"]["num_predict"],
                         100 + config.JSON_RETRY_EXTRA_TOKENS)
        self.assertIn("Повтори ответ целиком", session.payloads[1]["messages"][-1]["content"])

    def test_verified_fallback_contains_only_source_text(self):
        source = "Точная документальная формулировка о структуре потока E1."
        data = verified_source_fallback([{
            "text": source,
            "meta": {"source": "e1.docx", "page": 1, "section": ""},
        }])
        self.assertEqual(data["direct_answer"]["text"], source)
        self.assertEqual(data["direct_answer"]["evidence_quote"], source)
        self.assertEqual(data["direct_answer"]["source_ids"], [1])

    def test_overview_supplements_uncovered_chunks_with_exact_quotes(self):
        texts = [
            "Первый раздел содержит проверяемое описание общей характеристики потока E1.",
            "Второй раздел содержит сведения о физическом интерфейсе и схеме кодирования HDB3.",
            "Третий раздел подробно описывает структуру кадров и назначение временных интервалов.",
        ]
        hits = [{"text": text, "meta": {"source": "E1.docx", "page": 1, "section": ""}}
                for text in texts]
        raw = {"answer_type": "summary", "title": "E1",
               "direct_answer": {"text": texts[0], "source_ids": [1]},
               "question_understood": "yes", "needs_clarification": False,
               "clarifying_question": "", "evidence": [{
                   "claim": texts[0], "quote": texts[0], "source_id": 1,
                   "label": "", "value": "", "command": "", "kind": "fact",
               }], "missing_information": ["ошибочное утверждение"], "conflicts": []}
        with patch("rag._chat_json", return_value=raw):
            result = extract_evidence("Дай полную информацию для подготовки к опросу", hits)
        self.assertEqual({item["source_id"] for item in result["evidence"]}, {1, 2, 3})
        self.assertEqual(result["missing_information"], [])
        for item in result["evidence"]:
            self.assertIn(item["quote"], texts[item["source_id"] - 1])


class QuizTests(unittest.TestCase):
    def test_quiz_intent_and_question_count(self):
        self.assertTrue(is_quiz_request("Создай тест из 10 вопросов по материалу"))
        self.assertTrue(is_quiz_request("Нужна проверка знаний по документу"))
        self.assertFalse(is_quiz_request("Что такое тестовый интерфейс?"))
        self.assertEqual(quiz_question_count("Составь тест из 6 вопросов"), 6)
        self.assertEqual(quiz_question_count("Создай тест из 99 вопросов"), config.QUIZ_MAX_QUESTIONS)

    def test_general_quiz_context_covers_selected_documents(self):
        searcher = object.__new__(Searcher)
        searcher.chunks = [
            {"id": f"{source}::{i}", "source": source, "page": 1, "section": "",
             "text": f"Материал {source} {i}"}
            for source in ("a.txt", "b.txt") for i in range(5)
        ]
        hits = select_quiz_context(searcher, "Создай тест", ["a.txt", "b.txt"], limit=4)
        self.assertEqual(len(hits), 4)
        self.assertEqual({h["meta"]["source"] for h in hits}, {"a.txt", "b.txt"})

    def test_quiz_validation_rejects_unsupported_number(self):
        hits = [{"text": "Скорость канала составляет 2048 кбит/с.",
                 "meta": {"source": "manual.txt", "page": 1, "section": ""}}]
        raw = {"title": "Тест", "instructions": "Выберите ответ", "questions": [
            {"question": "Какова скорость канала согласно документу?",
             "options": ["2048 кбит/с", "1024 кбит/с", "512 кбит/с", "64 кбит/с"],
             "correct_index": 0, "explanation": "Указана скорость 2048 кбит/с.",
             "evidence_quote": "Скорость канала составляет 2048 кбит/с.",
             "source_ids": [1]},
            {"question": "Какова выдуманная скорость второго канала?",
             "options": ["9999 кбит/с", "8 кбит/с", "16 кбит/с", "32 кбит/с"],
             "correct_index": 0, "explanation": "Скорость равна 9999 кбит/с.",
             "evidence_quote": "Скорость канала составляет 9999 кбит/с.",
             "source_ids": [1]},
        ]}
        quiz = validate_quiz(raw, hits, 2)
        self.assertEqual(len(quiz["questions"]), 1)
        self.assertIn("2048", quiz["questions"][0]["options"][0])


class LearningPlanTests(unittest.TestCase):
    def test_learning_plan_intent_does_not_capture_configuration_plan(self):
        self.assertTrue(is_learning_plan_request("Составь план обучения по этому документу"))
        self.assertTrue(is_learning_plan_request("Разработай программу изучения материала"))
        self.assertFalse(is_learning_plan_request("Составь план настройки Cisco"))
        self.assertFalse(is_learning_plan_request("Что такое план обучения?"))

    def test_learning_plan_requires_exact_document_quote(self):
        hits = [{"text": "Цифровая дидактика организует обучение в цифровой среде.",
                 "meta": {"source": "manual.pdf", "page": 1, "section": "Основы"}}]
        base = {"title": "Курс", "purpose": "Изучить цифровую дидактику.",
                "final_assessment": "Объяснить материал.", "modules": [{
                    "title": "Основы", "topics": ["Цифровая дидактика"],
                    "learning_outcome": "Объяснить понятие своими словами.",
                    "practice": "Составить схему понятий.",
                    "assessment": "Ответить на вопросы.",
                    "evidence_quote": "Цифровая дидактика организует обучение в цифровой среде.",
                    "source_ids": [1],
                }]}
        self.assertEqual(len(validate_learning_plan(base, hits)["modules"]), 1)
        base["modules"][0]["evidence_quote"] = "Выдуманная цитата"
        with self.assertRaises(RuntimeError):
            validate_learning_plan(base, hits)


if __name__ == "__main__":
    unittest.main()
