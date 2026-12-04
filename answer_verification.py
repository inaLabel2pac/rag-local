"""Final display-boundary verification, including headings, table rows and commands."""
import copy
import re

import config
from chunking import tokenize
from semantic_verifier import verify_claim
from symbolic_verifier import constraints_supported

HEADINGS = {"Основные сведения", "Порядок действий", "Команды", "Проверка результата", "Откат изменений",
            "Основные параметры", "Учебные модули", "Итоговая проверка", "Применимость", "Важно"}


def verify_display(result):
    result = copy.deepcopy(result)
    hits = result.get("hits", [])
    audit = {"checked": 0, "quote_fallbacks": 0, "removed_rows": 0,
             "nli_enabled": bool(config.NLI_MODEL_DIR), "decisions": [], "rules_version": 2}

    def sources(ids):
        return [hits[sid - 1]["text"] for sid in ids
                if type(sid) is int and 1 <= sid <= len(hits)]

    def accepted(text, ids, quote=""):
        from pipeline_control import current_control
        if current_control():
            current_control().check()
        evidence = sources(ids)
        literal_quote = quote if quote and any(quote in source for source in evidence) else "\n".join(evidence)
        if not literal_quote:
            return False
        audit["checked"] += 1
        literal = bool(text) and (bool(quote and text == quote and any(quote in source for source in evidence))
                                  or any(text.strip() == source.strip() or text.strip() in
                                         {line.strip() for line in source.splitlines()} for source in evidence))
        from rag import _numbers_supported
        symbolic = constraints_supported(text, literal_quote) and _numbers_supported(text, ids, hits)
        status = "not_configured"
        if config.NLI_MODEL_DIR:
            status = verify_claim(literal_quote, text, config.NLI_MODEL_DIR, config.NLI_THRESHOLD)["status"]
        audit["decisions"].append(status if not literal else "literal_quote:" + status)
        if literal:
            return True  # Explicitly quote-only, never relabelled as semantic confirmation.
        if not symbolic:
            return False
        if config.NLI_MODEL_DIR:
            return status == "entailment"
        terms = set(tokenize(text))
        return bool(terms) and len(terms & set(tokenize(literal_quote))) / len(terms) >= .8

    def clean_item(item):
        item = copy.deepcopy(item)
        ids = item.get("source_ids", [])
        text = str(item.get("text", ""))
        if not accepted(text, ids, item.get("evidence_quote", "")):
            evidence = sources(ids)
            if not evidence:
                return None
            quote = item.get("evidence_quote", "")
            item["text"] = quote if quote and any(quote in value for value in evidence) else evidence[0]
            item["verification_status"] = "extractive_fallback"
            audit["quote_fallbacks"] += 1
        commands = item.get("commands", [])
        item["commands"] = [value for value in commands if isinstance(value, str)
                            and any(value in source for source in sources(ids)) and accepted(value, ids, value)]
        return item

    if (not result.get("structured") and not result.get("quiz") and hits
            and result.get("pipeline") in {"direct", "fallback"}):
        from rag import verified_source_fallback
        result["structured"] = verified_source_fallback(hits)
        result["pipeline"] = "display-verified-extractive"
    data = result.get("structured")
    if data:
        all_ids = list(range(1, len(hits) + 1))
        title = str(data.get("title", ""))
        if title not in HEADINGS and not accepted(title, all_ids):
            data["title"] = "Ответ по документам"
        direct = data.get("direct_answer", {})
        if direct.get("source_ids"):
            data["direct_answer"] = clean_item(direct) or ({"text": hits[0]["text"], "source_ids": [1]} if hits else
                                                           {"text": "Нет подтверждённых оснований.", "source_ids": []})
        elif data.get("answer_type") == "clarification":
            data["direct_answer"] = {"text": "Нужны дополнительные подтверждённые основания.", "source_ids": []}
        elif hits:
            data["direct_answer"] = {"text": hits[0]["text"], "source_ids": [1], "verification_status": "extractive_fallback"}
            audit["quote_fallbacks"] += 1
        for field in ("applicability", "warnings"):
            data[field] = [cleaned for item in data.get(field, []) if (cleaned := clean_item(item))]
        for section in data.get("sections", []):
            if section.get("heading") not in HEADINGS and not accepted(str(section.get("heading", "")), all_ids):
                section["heading"] = "Основные сведения"
            section["items"] = [cleaned for item in section.get("items", []) if (cleaned := clean_item(item))]
        for table in data.get("tables", []):
            ids = table.get("source_ids", [])
            table["heading"] = "Основные параметры"
            literal_table = False
            if table.get("literal_extraction"):
                from fact_store import _records
                literal_table = any(kind == "table" and extra.get("columns") == table.get("columns")
                                    and extra.get("rows") == table.get("rows")
                                    for source in sources(ids) for kind, _, _, _, _, extra in _records(source))
            rows = []
            for row in table.get("rows", []):
                text = " | ".join(row)
                confirmed = accepted(text, ids)
                if confirmed or literal_table or (not config.NLI_MODEL_DIR and any(
                        all(cell in line for cell in row) and constraints_supported(" ".join(row), line)
                        for source in sources(ids) for line in source.splitlines())):
                    rows.append(row)
                else:
                    audit["removed_rows"] += 1
            table["rows"] = rows
            table["columns"] = [value if accepted(value, ids) or literal_table or value in {"Параметр", "Значение", "Источник"}
                                else f"Столбец {i + 1}" for i, value in enumerate(table.get("columns", []))]
        data["tables"] = [table for table in data.get("tables", []) if table["rows"]]
        if data.get("missing_information"):
            data["missing_information"] = ["Не удалось подтвердить все необходимые сведения."]
        if data.get("clarification_question"):
            data["clarification_question"] = "Уточните область вопроса или выберите дополнительные документы."
        from rag import structured_to_markdown, structured_source_ids
        result["answer"] = structured_to_markdown(data)
        result["used_source_ids"] = structured_source_ids(data)
    if result.get("quiz"):
        quiz = result["quiz"]
        from rag import _numbers_supported
        quiz["questions"] = [item for item in quiz["questions"] if
            _numbers_supported(item["question"], item["source_ids"], hits) and accepted(
                item["options"][item["correct_index"]] + " " + item["explanation"], item["source_ids"], item["evidence_quote"])]
        if not quiz["questions"]:
            raise RuntimeError("Не удалось подтвердить правильные ответы теста")
        quiz["generated_count"] = len(quiz["questions"])
        quiz["title"] = "Проверка знаний по документам"
        quiz["instructions"] = "Выберите один вариант. Неверные варианты — учебные дистракторы, не утверждения о документе."
        result["answer"] = f'Сформирован тест: {len(quiz["questions"])} вопросов.'
        result["used_source_ids"] = sorted({sid for item in quiz["questions"] for sid in item["source_ids"]})
    if audit["quote_fallbacks"]:
        result["notice"] = " · ".join(filter(None, [result.get("notice", ""),
            "Неподтверждённые формулировки заменены дословными основаниями; цитата не гарантирует истинность источника."]))
    result["verification"] = audit
    return result


def attach_literal_tables(question, result):
    if not result.get("structured") or not re.search(r"таблиц|график|диаграм", question, re.I):
        return result
    from fact_store import _records
    tables = result["structured"].setdefault("tables", [])
    seen = {repr((table.get("columns"), table.get("rows"), table.get("source_ids"))) for table in tables}
    for sid, hit in enumerate(result.get("hits", []), 1):
        for kind, _, _, _, _, extra in _records(hit["text"]):
            key = repr((extra.get("columns"), extra.get("rows"), [sid]))
            if kind == "table" and key in seen:
                for table in tables:
                    if repr((table.get("columns"), table.get("rows"), table.get("source_ids"))) == key:
                        table["literal_extraction"] = True
            elif kind == "table" and len(tables) < 10:
                tables.append({"heading": "Основные параметры", "columns": extra["columns"], "rows": extra["rows"],
                               "source_ids": [sid], "literal_extraction": True})
                seen.add(key)
    return result
