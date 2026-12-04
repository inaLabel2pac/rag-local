"""Conservative exact matching of explicit model/version requests to document metadata."""
import re


def requested_scope(question):
    patterns = {
        "models": r"\b(?:модел[ьи]|model)\s*[:№#-]*\s*([A-Za-zА-Яа-я0-9][A-Za-zА-Яа-я0-9._/-]*\d[A-Za-zА-Яа-я0-9._/-]*)",
        "versions": r"\b(?:верс(?:ия|ии|ию)|version|release|прошивк[аи])\s*[:№#v-]*\s*([A-Za-z]?\d+(?:\.\d+){1,4}(?:\([A-Za-z0-9.]+\))?)",
        "revisions": r"\bредакци[яи]\s*[:№#-]*\s*([\d.]+)",
        "as_of": r"(?:по состоянию на|на дату)\s+(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})",
    }
    return {key: sorted({match.rstrip(".,;:").casefold() for match in re.findall(pattern, str(question), re.I)})
            for key, pattern in patterns.items()}


def inspect_scope(question, technical):
    request = requested_scope(question)
    conflicts, missing, ambiguous = [], [], []
    for field, requested in request.items():
        if not requested:
            continue
        if field == "as_of":
            from symbolic_verifier import date_tokens
            dates = set().union(*(date_tokens(value) for value in requested))
            lower, upper = technical.get("valid_from", []), technical.get("valid_to", [])
            if len(lower) > 1 or len(upper) > 1:
                ambiguous.append(field)
            elif not lower and not upper:
                missing.append(field)
            elif any(value.startswith("invalid:") or (lower and value < lower[0]) or (upper and value > upper[0]) for value in dates):
                conflicts.append(field)
            continue
        values = technical.get(field, []) if isinstance(technical, dict) else []
        available = {str(value).casefold() for value in values} if isinstance(values, list) else set()
        if not available:
            missing.append(field)
        elif not set(requested).issubset(available):
            conflicts.append(field)
        elif len(available) > len(requested):
            ambiguous.append(field)
    if conflicts:
        status = "incompatible"
    elif missing:
        status = "unknown"
    elif ambiguous:
        status = "ambiguous"
    elif any(request.values()):
        status = "matched_explicit_metadata"
    else:
        status = "unconstrained"
    return {"status": status, "request": request,
            "conflicts": conflicts, "missing": missing, "ambiguous": ambiguous}


def select_applicable(question, hits, intent):
    """Never infer compatibility from absent metadata or compare mixed scopes as one."""
    annotated = [{**hit, "applicability_check": inspect_scope(
        question, hit.get("meta", {}).get("technical", {}))} for hit in hits]
    if intent in {"comparison", "overview"}:
        return annotated, None
    if not any(requested_scope(question).values()):
        return annotated, None
    matched = [hit for hit in annotated if hit["applicability_check"]["status"] == "matched_explicit_metadata"]
    if matched or not annotated:
        return matched, None
    return annotated, {
        "answer_type": "clarification", "title": "Применимость источников не подтверждена",
        "direct_answer": {"text": "В найденных источниках не подтверждена применимость к явно указанной модели или версии.",
                          "source_ids": []},
        "applicability": [], "sections": [], "tables": [], "warnings": [],
        "missing_information": ["Нужен источник с однозначной областью применимости."],
        "clarification_question": "Выберите документ для нужной модели/версии или уточните область запроса.",
    }
