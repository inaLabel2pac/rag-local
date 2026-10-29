"""Экспорт сформированного теста в редактируемый документ DOCX."""
from io import BytesIO


_LETTERS = "АБВГ"


def normalize_quiz(value):
    """Проверяет данные теста, полученные от веб-клиента, перед экспортом."""
    if not isinstance(value, dict):
        raise ValueError("Некорректные данные теста")
    title = str(value.get("title", "")).strip()[:200] or "Проверка знаний"
    instructions = str(value.get("instructions", "")).strip()[:1000]
    source_map = {}
    for item in value.get("sources", []):
        if not isinstance(item, dict):
            continue
        try:
            source_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if 1 <= source_id <= 100:
            source_map[source_id] = {
                "id": source_id,
                "name": str(item.get("name", "")).strip()[:300],
                "page": str(item.get("page", "")).strip()[:30],
                "section": str(item.get("section", "")).strip()[:300],
            }

    questions = []
    for item in value.get("questions", []):
        if not isinstance(item, dict) or len(questions) >= 30:
            continue
        question = str(item.get("question", "")).strip()[:2000]
        options = [str(option).strip()[:1000] for option in item.get("options", [])]
        correct = item.get("correct_index")
        explanation = str(item.get("explanation", "")).strip()[:3000]
        if (not question or len(options) != 4 or any(not option for option in options)
                or isinstance(correct, bool) or not isinstance(correct, int)
                or not 0 <= correct < 4):
            continue
        source_ids = []
        for source_id in item.get("source_ids", []):
            try:
                source_id = int(source_id)
            except (TypeError, ValueError):
                continue
            if source_id in source_map and source_id not in source_ids:
                source_ids.append(source_id)
        questions.append({"question": question, "options": options,
                          "correct_index": correct, "explanation": explanation,
                          "source_ids": source_ids})
    if not questions:
        raise ValueError("В тесте нет корректных вопросов для экспорта")
    return {"title": title, "instructions": instructions,
            "questions": questions, "sources": source_map}


def _set_cell_shading(cell, fill):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shading)


def build_quiz_docx(value, with_answers=False):
    """Возвращает DOCX в bytes: раздаточный вариант или вариант с ключом."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt, RGBColor

    quiz = normalize_quiz(value)
    document = Document()
    section = document.sections[0]
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(5)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(quiz["title"])
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(24, 39, 46)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run(
        "Вариант с ответами" if with_answers else "Материал для обучающегося")
    subtitle_run.bold = True
    subtitle_run.font.size = Pt(10)

    table = document.add_table(rows=2, cols=2)
    table.autofit = False
    table.columns[0].width = Cm(10.5)
    table.columns[1].width = Cm(6.0)
    table.cell(0, 0).text = "ФИО: __________________________________________"
    table.cell(0, 1).text = "Группа: __________________"
    table.cell(1, 0).text = "Дата: _________________________________________"
    table.cell(1, 1).text = f"Вопросов: {len(quiz['questions'])}"
    for row in table.rows:
        for cell in row.cells:
            _set_cell_shading(cell, "EEF0ED")
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(2)
                for cell_run in paragraph.runs:
                    cell_run.font.name = "Arial"
                    cell_run.font.size = Pt(9)

    if quiz["instructions"]:
        instructions = document.add_paragraph()
        instructions.paragraph_format.space_before = Pt(8)
        instructions.add_run("Инструкция: ").bold = True
        instructions.add_run(quiz["instructions"])

    for index, item in enumerate(quiz["questions"], 1):
        question = document.add_paragraph()
        question.paragraph_format.space_before = Pt(9)
        question.paragraph_format.keep_with_next = True
        question.add_run(f"{index}. {item['question']}").bold = True
        for option_index, option in enumerate(item["options"]):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.5)
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.add_run(f"□ {_LETTERS[option_index]}. {option}")

    if with_answers:
        document.add_page_break()
        key_title = document.add_paragraph()
        key_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        key_run = key_title.add_run("КЛЮЧ И МЕТОДИЧЕСКИЕ ПОЯСНЕНИЯ")
        key_run.bold = True
        key_run.font.size = Pt(14)
        for index, item in enumerate(quiz["questions"], 1):
            answer = document.add_paragraph()
            answer.paragraph_format.space_before = Pt(9)
            answer.add_run(
                f"{index}. {_LETTERS[item['correct_index']]}. "
                f"{item['options'][item['correct_index']]}").bold = True
            if item["explanation"]:
                explanation = document.add_paragraph()
                explanation.add_run("Пояснение: ").bold = True
                explanation.add_run(item["explanation"])
            refs = []
            for source_id in item["source_ids"]:
                source = quiz["sources"][source_id]
                ref = source["name"] or f"Источник {source_id}"
                if source["page"] and source["page"] != "0":
                    ref += f", стр. {source['page']}"
                if source["section"]:
                    ref += f", раздел «{source['section']}»"
                refs.append(ref)
            if refs:
                source_paragraph = document.add_paragraph()
                source_paragraph.add_run("Основание: ").bold = True
                source_paragraph.add_run("; ".join(refs))

    output = BytesIO()
    document.save(output)
    return output.getvalue()
