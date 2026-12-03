import unittest

from query_router import route_query


class QueryRouterTests(unittest.TestCase):
    def test_auto_routes_simple_fact_to_fast(self):
        plan = route_query("Какая частота канала E1?")
        self.assertEqual(plan.mode, "FAST")
        self.assertTrue(plan.allow_extractive)
        self.assertEqual(plan.context_chunks, 3)

    def test_auto_routes_procedure_to_deep(self):
        plan = route_query("Как настроить интерфейс и проверить результат?")
        self.assertEqual(plan.mode, "DEEP")
        self.assertEqual(plan.intent, "procedure")

    def test_auto_routes_detailed_request_to_deep(self):
        self.assertEqual(route_query("Подробно объясни работу канала").mode, "DEEP")

    def test_auto_routes_general_explanation_to_balanced(self):
        self.assertEqual(route_query("Объясни назначение E1").mode, "BALANCED")

    def test_explicit_balanced_is_respected_for_procedures(self):
        plan = route_query("Как настроить интерфейс?", "BALANCED")
        self.assertEqual(plan.mode, "BALANCED")
        self.assertEqual(plan.requested_mode, "BALANCED")

    def test_fast_escalates_complex_questions_to_deep(self):
        plan = route_query("Сравни две версии и объясни различия", "FAST")
        self.assertEqual(plan.mode, "DEEP")
        self.assertIn("эскалирован", plan.reason)

    def test_deep_mode_is_explicit(self):
        self.assertEqual(route_query("Что это?", "DEEP").mode, "DEEP")

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            route_query("Какой параметр?", "SUPERFAST")


if __name__ == "__main__":
    unittest.main()
