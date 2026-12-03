import unittest

from visual_answers import from_structured_answer, render_visual_answer, validate_visual_answer


class VisualAnswerTests(unittest.TestCase):
    def test_structured_answer_maps_to_allowlisted_blocks(self):
        structured = {
            "answer_type": "fact", "title": "Параметры",
            "direct_answer": {"text": "Частота 50 МГц", "source_ids": [1]},
            "applicability": [], "sections": [],
            "tables": [{"columns": ["Параметр", "Значение"],
                        "rows": [["Частота", "50 МГц"]], "source_ids": [1]}],
            "warnings": [],
        }
        visual = from_structured_answer(structured, evidence_count=1)
        self.assertEqual([block["type"] for block in visual["blocks"]], ["text", "table"])
        self.assertEqual(visual["blocks"][1]["rows"][0][1], "50 МГц")

    def test_html_content_is_escaped(self):
        data = {"schema_version": 1, "answer_type": "fact", "title": "<img src=x>",
                "blocks": [{"type": "quote", "text": "<script>alert(1)</script>",
                            "evidence_ids": [1]}]}
        rendered = render_visual_answer(data, evidence_count=1)
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img src=x>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&lt;img src=x&gt;", rendered)

    def test_unknown_component_and_arbitrary_attributes_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_visual_answer({"schema_version": 1, "answer_type": "fact", "title": "x",
                                    "blocks": [{"type": "script", "text": "alert(1)"}]}, 1)
        with self.assertRaises(ValueError):
            validate_visual_answer({"schema_version": 1, "answer_type": "fact", "title": "x",
                                    "blocks": [{"type": "text", "text": "x", "evidence_ids": [1],
                                                "onclick": "run()"}]}, 1)

    def test_unknown_evidence_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_visual_answer({"schema_version": 1, "answer_type": "fact", "title": "x",
                                    "blocks": [{"type": "text", "text": "x", "evidence_ids": [2]}]}, 1)

    def test_table_shape_and_schema_version_are_strict(self):
        with self.assertRaises(ValueError):
            validate_visual_answer({"schema_version": True, "answer_type": "fact", "title": "x",
                                    "blocks": []}, 1)
        with self.assertRaises(ValueError):
            validate_visual_answer({"schema_version": 1, "answer_type": "fact", "title": "x",
                                    "blocks": [{"type": "table", "columns": ["a", "b"],
                                                "rows": [["one"]], "evidence_ids": [1]}]}, 1)

    def test_procedure_becomes_checklist_with_per_step_evidence_and_commands(self):
        structured = {"answer_type": "procedure", "title": "Настройка",
                      "direct_answer": {"text": "Следуйте порядку", "source_ids": [1]},
                      "sections": [{"heading": "Команды", "style": "steps", "items": [
                          {"text": "Проверьте канал", "commands": ["show e1 status"], "source_ids": [2]},
                          {"text": "Проверьте интерфейс", "commands": [], "source_ids": [1]},
                      ]}]}
        visual = from_structured_answer(structured, 2)
        checklist = next(block for block in visual["blocks"] if block["type"] == "checklist")
        self.assertEqual(checklist["items"][0]["evidence_ids"], [2])
        self.assertEqual(checklist["items"][1]["evidence_ids"], [1])
        rendered = render_visual_answer(visual, 2)
        self.assertEqual(rendered.count('type="checkbox"'), 2)
        self.assertIn("show e1 status", rendered)
        self.assertIn("<h3>Команды", rendered)

    def test_nonprocedure_commands_are_not_lost_by_visual_conversion(self):
        structured = {"answer_type": "explanation", "title": "Проверка",
                      "direct_answer": {"text": "Проверьте состояние", "source_ids": [1]},
                      "sections": [{"style": "bullets", "items": [
                          {"text": "Команда", "commands": ["show <interface>"], "source_ids": [1]}]}]}
        rendered = render_visual_answer(from_structured_answer(structured, 1), 1)
        self.assertIn("<pre><code>show &lt;interface&gt;</code></pre>", rendered)

    def test_each_code_block_stays_with_its_own_text(self):
        structured = {"answer_type": "explanation", "title": "Проверка",
                      "sections": [{"style": "bullets", "items": [
                          {"text": "Канал A", "commands": ["show a"], "source_ids": [1]},
                          {"text": "Канал B", "commands": ["show b"], "source_ids": [2]},
                      ]}]}
        visual = from_structured_answer(structured, 2)
        self.assertEqual([(block["type"], block["evidence_ids"]) for block in visual["blocks"]],
                         [("text", [1]), ("code", [1]), ("text", [2]), ("code", [2])])

    def test_checklist_cannot_execute_document_html_or_supply_handlers(self):
        data = {"schema_version": 1, "answer_type": "procedure", "title": "x", "blocks": [
            {"type": "checklist", "items": [{"text": "<img src=x onerror=run()>",
                                              "commands": ["<script>run()</script>"], "evidence_ids": [1]}]}]}
        rendered = render_visual_answer(data, 1)
        self.assertNotIn("<img", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        data["blocks"][0]["items"][0]["onclick"] = "run()"
        with self.assertRaises(ValueError):
            validate_visual_answer(data, 1)

    def test_code_and_each_checklist_item_require_valid_evidence(self):
        for block in ({"type": "code", "text": "show status", "evidence_ids": []},
                      {"type": "checklist", "items": [{"text": "Шаг", "commands": [], "evidence_ids": []}]},
                      {"type": "checklist", "items": [{"text": "Шаг", "commands": [], "evidence_ids": [2]}]}):
            with self.subTest(block=block), self.assertRaises(ValueError):
                validate_visual_answer({"schema_version": 1, "answer_type": "procedure",
                                        "title": "x", "blocks": [block]}, 1)

    def test_clarification_and_missing_information_remain_visible(self):
        structured = {"answer_type": "clarification", "title": "Уточнение",
                      "direct_answer": {"text": "Недостаточно данных", "source_ids": []},
                      "missing_information": ["Версия ПО не определена"],
                      "clarification_question": "Какую версию вы используете?"}
        rendered = render_visual_answer(from_structured_answer(structured, 0), 0)
        self.assertIn("Версия ПО не определена", rendered)
        self.assertIn("Какую версию вы используете?", rendered)


if __name__ == "__main__":
    unittest.main()
