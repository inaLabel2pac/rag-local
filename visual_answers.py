"""Allow-listed Visual Answer Protocol with deterministic, escaped HTML output."""
from __future__ import annotations

import html
import math
import re

MAX_BLOCKS = 100
MAX_TEXT = 12000
BLOCK_TYPES = {"text", "quote", "warning", "steps", "table", "code", "checklist", "heading", "bar_chart", "flow"}


def _text(value, label):
    if not isinstance(value, str) or len(value) > MAX_TEXT:
        raise ValueError(f"Некорректное поле visual answer: {label}")
    return value


def _evidence_ids(values, evidence_count):
    if not isinstance(values, list):
        raise ValueError("evidence_ids должен быть массивом")
    ids = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= evidence_count:
            raise ValueError("Visual answer содержит неизвестный evidence id")
        if value not in ids:
            ids.append(value)
    return ids


def validate_visual_answer(data, evidence_count):
    """Strictly validate the UI payload; arbitrary keys/code are never accepted."""
    if not isinstance(data, dict) or set(data) != {"schema_version", "answer_type", "title", "blocks"}:
        raise ValueError("Некорректная структура Visual Answer")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1 \
            or not isinstance(data["blocks"], list) \
            or len(data["blocks"]) > MAX_BLOCKS:
        raise ValueError("Неподдерживаемая версия или размер Visual Answer")
    answer_type = _text(data["answer_type"], "answer_type")
    title = _text(data["title"], "title")
    blocks = []
    for block in data["blocks"]:
        if not isinstance(block, dict) or block.get("type") not in BLOCK_TYPES:
            raise ValueError("Тип visual block запрещён")
        kind = block["type"]
        expected = {
            "text": {"type", "text", "evidence_ids"},
            "quote": {"type", "text", "evidence_ids"},
            "warning": {"type", "text", "evidence_ids"},
            "code": {"type", "text", "evidence_ids"},
            "heading": {"type", "text", "evidence_ids"},
            "checklist": {"type", "items"},
            "bar_chart": {"type", "title", "unit", "points"},
            "flow": {"type", "steps", "derived_display_order"},
            "steps": {"type", "items", "evidence_ids"},
            "table": {"type", "columns", "rows", "evidence_ids"},
        }[kind]
        if set(block) != expected:
            raise ValueError(f"Недопустимые поля для блока {kind}")
        item = {"type": kind}
        if kind not in {"checklist", "bar_chart", "flow"}:
            item["evidence_ids"] = _evidence_ids(block["evidence_ids"], evidence_count)
        if kind in {"text", "quote", "warning", "code", "heading"}:
            item["text"] = _text(block["text"], "text")
            if kind == "code" and not item["evidence_ids"]:
                raise ValueError("Командный блок должен иметь документальное основание")
        elif kind == "checklist":
            if not isinstance(block["items"], list) or not 1 <= len(block["items"]) <= 100:
                raise ValueError("Некорректный checklist")
            item["items"] = []
            for entry in block["items"]:
                if not isinstance(entry, dict) or set(entry) != {"text", "commands", "evidence_ids"}:
                    raise ValueError("Некорректные поля пункта checklist")
                refs = _evidence_ids(entry["evidence_ids"], evidence_count)
                commands = entry["commands"]
                if not refs or not isinstance(commands, list) or len(commands) > 30:
                    raise ValueError("Пункт checklist требует основания и ограниченного списка команд")
                item["items"].append({"text": _text(entry["text"], "checklist text"),
                                      "commands": [_text(value, "command") for value in commands],
                                      "evidence_ids": refs})
        elif kind == "bar_chart":
            points = block["points"]
            if not isinstance(points, list) or not 1 <= len(points) <= 40:
                raise ValueError("Некорректный график")
            item.update(title=_text(block["title"], "chart title"), unit=_text(block["unit"], "chart unit"), points=[])
            for point in points:
                if not isinstance(point, dict) or set(point) != {"label", "value", "evidence_ids"}:
                    raise ValueError("Недопустимая точка графика")
                value = point["value"]
                refs = _evidence_ids(point["evidence_ids"], evidence_count)
                if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e12 or not refs:
                    raise ValueError("Точка графика требует конечного значения и evidence")
                item["points"].append({"label": _text(point["label"], "point label"), "value": value, "evidence_ids": refs})
        elif kind == "flow":
            if block["derived_display_order"] is not True or not isinstance(block["steps"], list) or not 1 <= len(block["steps"]) <= 12:
                raise ValueError("Схема допускает только явно помеченный порядок отображения")
            item.update(steps=[], derived_display_order=True)
            for step in block["steps"]:
                if not isinstance(step, dict) or set(step) != {"text", "evidence_ids"}:
                    raise ValueError("Недопустимый узел схемы")
                refs = _evidence_ids(step["evidence_ids"], evidence_count)
                if not refs:
                    raise ValueError("Узел схемы требует evidence")
                item["steps"].append({"text": _text(step["text"], "flow text"), "evidence_ids": refs})
        elif kind == "steps":
            if not isinstance(block["items"], list) or len(block["items"]) > 100:
                raise ValueError("Некорректный список шагов")
            item["items"] = [_text(value, "step") for value in block["items"]]
        else:
            columns, rows = block["columns"], block["rows"]
            if (not isinstance(columns, list) or not 1 <= len(columns) <= 30
                    or not isinstance(rows, list) or len(rows) > 200):
                raise ValueError("Некорректная таблица visual answer")
            item["columns"] = [_text(value, "column") for value in columns]
            item["rows"] = []
            for row in rows:
                if not isinstance(row, list) or len(row) != len(columns):
                    raise ValueError("Размер строки таблицы не совпадает с columns")
                item["rows"].append([_text(value, "cell") for value in row])
        blocks.append(item)
    return {"schema_version": 1, "answer_type": answer_type, "title": title, "blocks": blocks}


def from_structured_answer(data, evidence_count):
    """Convert the already-verified legacy answer object without making new claims."""
    if not data:
        return None
    blocks = []
    direct = data.get("direct_answer") or {}
    if direct.get("text"):
        ids = direct.get("source_ids", [])
        blocks.append({"type": "text", "text": str(direct["text"]), "evidence_ids": ids})
    for item in data.get("applicability", []):
        blocks.append({"type": "text", "text": str(item.get("text", "")),
                       "evidence_ids": item.get("source_ids", [])})
    for section in data.get("sections", []):
        items = section.get("items", [])
        if section.get("heading"):
            blocks.append({"type": "heading", "text": str(section["heading"]), "evidence_ids": []})
        if data.get("answer_type") == "procedure" and section.get("style") == "steps" and items:
            blocks.append({"type": "checklist", "items": [
                {"text": str(item.get("text", "")), "commands": item.get("commands", []),
                 "evidence_ids": item.get("source_ids", [])} for item in items]})
            continue
        for item in items:
            if section.get("style") == "steps":
                blocks.append({"type": "steps", "items": [str(item.get("text", ""))],
                               "evidence_ids": item.get("source_ids", [])})
            else:
                blocks.append({"type": "text", "text": str(item.get("text", "")),
                               "evidence_ids": item.get("source_ids", [])})
            commands = item.get("commands", [])
            if commands:
                blocks.append({"type": "code", "text": "\n".join(commands),
                               "evidence_ids": item.get("source_ids", [])})
    for table in data.get("tables", []):
        blocks.append({"type": "table", "columns": [str(x) for x in table.get("columns", [])],
                       "rows": [[str(cell) for cell in row] for row in table.get("rows", [])],
                       "evidence_ids": table.get("source_ids", [])})
    for item in data.get("warnings", []):
        blocks.append({"type": "warning", "text": str(item.get("text", "")),
                       "evidence_ids": item.get("source_ids", [])})
    if data.get("missing_information"):
        blocks.append({"type": "heading", "text": "В документах не уточняется", "evidence_ids": []})
        blocks.extend({"type": "text", "text": str(value), "evidence_ids": []}
                      for value in data["missing_information"])
    if data.get("clarification_question"):
        blocks.append({"type": "text", "text": str(data["clarification_question"]), "evidence_ids": []})
    return validate_visual_answer({"schema_version": 1,
                                   "answer_type": str(data.get("answer_type", "explanation")),
                                   "title": str(data.get("title", "Ответ по документам")),
                                   "blocks": blocks}, evidence_count)


def render_visual_answer(data, evidence_count):
    """Render safe HTML from validated values; no model/document HTML or scripts execute."""
    view = validate_visual_answer(data, evidence_count)
    parts = [f'<section class="visual-answer"><h2>{html.escape(view["title"])}</h2>']

    def citations(values):
        return "".join(f'<span class="cite">[{value}]</span>' for value in values)

    for block in view["blocks"]:
        ids = citations(block.get("evidence_ids", []))
        if block["type"] == "warning":
            parts.append(f'<div class="warning-box">{html.escape(block["text"])} {ids}</div>')
        elif block["type"] == "quote":
            parts.append(f'<blockquote>{html.escape(block["text"])} {ids}</blockquote>')
        elif block["type"] == "heading":
            parts.append(f'<h3>{html.escape(block["text"])} {ids}</h3>')
        elif block["type"] == "code":
            parts.append(f'<pre><code>{html.escape(block["text"])}</code></pre>{ids}')
        elif block["type"] == "checklist":
            parts.append('<ol class="answer-list evidence-checklist">')
            for item in block["items"]:
                parts.append('<li><label><input type="checkbox"> '
                             f'{html.escape(item["text"])} {citations(item["evidence_ids"])}</label>')
                if item["commands"]:
                    commands = html.escape("\n".join(item["commands"]))
                    parts.append(f'<pre><code>{commands}</code></pre>')
                parts.append('</li>')
            parts.append('</ol>')
        elif block["type"] == "bar_chart":
            scale = max(abs(point["value"]) for point in block["points"]) or 1
            parts.append(f'<figure><figcaption>{html.escape(block["title"])} ({html.escape(block["unit"])})'
                         ' — длина полос пропорциональна модулю; знак указан в подписи.</figcaption>')
            for point in block["points"]:
                width = abs(point["value"]) / scale * 100
                parts.append(f'<div>{html.escape(point["label"])}: {point["value"]} {html.escape(block["unit"])} '
                             f'{citations(point["evidence_ids"])}<div style="height:12px;background:#627b94;width:{width:.3f}%"></div></div>')
            parts.append('</figure>')
        elif block["type"] == "flow":
            parts.append('<figure><figcaption>Связи — интерпретация порядка отображения, не отдельные факты.</figcaption><ol>')
            for step in block["steps"]:
                parts.append(f'<li style="border:1px solid;padding:8px;margin:6px">{html.escape(step["text"])} '
                             f'{citations(step["evidence_ids"])}</li>')
            parts.append('</ol></figure>')
        elif block["type"] == "steps":
            steps = "".join(f"<li>{html.escape(text)}</li>" for text in block["items"])
            parts.append(f'<ol class="answer-list">{steps}</ol>{ids}')
        elif block["type"] == "table":
            head = "".join(f"<th>{html.escape(text)}</th>" for text in block["columns"])
            rows = "".join("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row)
                           + "</tr>" for row in block["rows"])
            parts.append(f'<table class="evidence-table"><thead><tr>{head}</tr></thead>'
                         f'<tbody>{rows}</tbody></table>{ids}')
        else:
            parts.append(f'<p>{html.escape(block["text"])} {ids}</p>')
    parts.append("</section>")
    return "".join(parts)


def derived_visuals(question, structured, hits):
    """Charts use literal same-line values; flow links are explicitly interpreted."""
    blocks = []
    if not structured:
        return blocks
    if re.search(r"график|диаграмм", question, re.I):
        from fact_store import QUANTITY
        from symbolic_verifier import conditions
        for table in structured.get("tables", []):
            if any(conditions(hits[sid - 1]["text"]) for sid in table.get("source_ids", []) if 1 <= sid <= len(hits)):
                continue  # Do not strip conditional applicability from a chart.
            points, units = [], set()
            for row in table.get("rows", []):
                if len(row) != 2:
                    continue
                match = QUANTITY.fullmatch(row[1].strip())
                if not match:
                    continue
                ids = [sid for sid in table.get("source_ids", []) if 1 <= sid <= len(hits)
                       and any(row[0] in line and row[1] in line for line in hits[sid - 1]["text"].splitlines())]
                if ids:
                    units.add(match["unit"])
                    points.append({"label": row[0], "value": float(match["value"].replace(",", ".")), "evidence_ids": ids})
            if 1 < len(points) <= 40 and len(units) == 1:
                label = table.get("columns", ["", "Значение"])
                blocks.append({"type": "bar_chart", "title": "Значения из документов: " + (label[1] if len(label) > 1 else "Значение"),
                               "unit": units.pop(), "points": points})
    if re.search(r"схем|блок-схем", question, re.I):
        steps = [{"text": item["text"], "evidence_ids": item["source_ids"]}
                 for section in structured.get("sections", []) if section.get("style") == "steps"
                 for item in section.get("items", []) if item.get("source_ids")]
        if 1 < len(steps) <= 12:
            blocks.append({"type": "flow", "steps": steps, "derived_display_order": True})
    return blocks
