"""Deterministic query routing; classification never invokes an LLM."""
from __future__ import annotations

from dataclasses import asdict, dataclass

MODES = {"AUTO", "FAST", "BALANCED", "DEEP"}


@dataclass(frozen=True)
class QueryPlan:
    requested_mode: str
    mode: str
    intent: str
    reason: str
    context_chunks: int
    allow_extractive: bool

    def to_dict(self):
        return asdict(self)


def classify_intent(question):
    q = " ".join(str(question).lower().replace("ё", "е").split())
    if any(x in q for x in ("дай полную информацию", "полный обзор", "всю информацию",
                             "подготовк", "изучи весь", "обзор документа", "подробно",
                             "междокумент", "нескольких документов")):
        return "overview"
    if any(x in q for x in ("сравн", "отлич", "разниц", "между документами")):
        return "comparison"
    if any(x in q for x in ("не работает", "ошибк", "неисправ", "диагност", "устран")):
        return "diagnostic"
    if any(x in q for x in ("как настро", "как установ", "пошаг", "порядок действий",
                             "инструкц", "что делать", "все этап", "все шаг")):
        return "procedure"
    if any(x in q for x in ("цитат", "дослов", "где указан", "на какой странице")):
        return "quote"
    if any(x in q for x in ("сколько", "какой", "какая", "каково", "какова", "чему равн",
                             "как называется", "назови", "укажи")):
        return "fact"
    if any(x in q for x in ("таблиц", "график", "изображен", "рисунок", "схем")):
        return "visual_lookup"
    return "explanation"


def route_query(question, requested_mode="AUTO"):
    requested = str(requested_mode or "AUTO").upper()
    if requested not in MODES:
        raise ValueError(f"Неизвестный режим запроса: {requested}")
    intent = classify_intent(question)
    complex_intents = {"overview", "comparison", "diagnostic", "procedure"}
    if requested == "AUTO":
        if intent in {"fact", "quote"}:
            mode, reason = "FAST", "Простой факт/цитата: сначала extractive retrieval."
        elif intent in complex_intents:
            mode, reason = "DEEP", "Обзорный или многоаспектный запрос требует иерархического поиска."
        else:
            mode, reason = "BALANCED", "Стандартный запрос: обычный retrieval с проверкой."
    elif requested == "FAST" and intent in complex_intents:
        mode, reason = "DEEP", "FAST эскалирован: запрос требует покрытия нескольких аспектов."
    else:
        mode, reason = requested, "Режим выбран пользователем."
    context_chunks = {"FAST": 3, "BALANCED": 6, "DEEP": 14}[mode]
    return QueryPlan(requested, mode, intent, reason, context_chunks,
                     allow_extractive=mode in {"FAST", "BALANCED"} and intent in {"fact", "quote"})


def rerank_budget(question, requested_mode="AUTO", k=5):
    import config
    mode = route_query(question, requested_mode).mode
    target = {"FAST": config.RERANK_FAST_CANDIDATES,
              "BALANCED": config.RERANK_BALANCED_CANDIDATES,
              "DEEP": config.RERANK_CANDIDATES}[mode]
    return max(int(k), min(config.CANDIDATES, target))
