import unittest
from io import BytesIO

from docx import Document

from quiz_export import build_quiz_docx, normalize_quiz


QUIZ = {
    "title": "Проверка знаний по E1",
    "instructions": "Выберите один правильный вариант.",
    "sources": [{"id": 1, "name": "E1.docx", "page": 2, "section": "Структура"}],
    "questions": [{
        "question": "Какова номинальная скорость потока E1?",
        "options": ["2048 кбит/с", "1024 кбит/с", "512 кбит/с", "64 кбит/с"],
        "correct_index": 0,
        "explanation": "В документе указана скорость 2048 кбит/с.",
        "source_ids": [1],
    }],
}


class QuizExportTests(unittest.TestCase):
    def test_student_version_does_not_contain_answer_key(self):
        document = Document(BytesIO(build_quiz_docx(QUIZ, with_answers=False)))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        self.assertIn("Материал для обучающегося", text)
        self.assertNotIn("КЛЮЧ И МЕТОДИЧЕСКИЕ ПОЯСНЕНИЯ", text)
        self.assertNotIn("Пояснение:", text)

    def test_teacher_version_contains_answer_and_source(self):
        document = Document(BytesIO(build_quiz_docx(QUIZ, with_answers=True)))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        self.assertIn("КЛЮЧ И МЕТОДИЧЕСКИЕ ПОЯСНЕНИЯ", text)
        self.assertIn("А. 2048 кбит/с", text)
        self.assertIn("E1.docx, стр. 2", text)

    def test_invalid_questions_are_rejected(self):
        with self.assertRaises(ValueError):
            normalize_quiz({"questions": [{"question": "Нет вариантов"}]})


if __name__ == "__main__":
    unittest.main()
