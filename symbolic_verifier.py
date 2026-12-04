"""Conservative signed quantities, ranges, comparisons, dates and explicit conditions."""
from datetime import date
from decimal import Decimal
import re

UNIT_PATTERN = (r"Гбит/с|Мбит/с|Кбит/с|кбит/с|бит/с|Gbit/s|Mbit/s|Kbit/s|bit/s|"
                r"GHz|MHz|kHz|Hz|ghz|mhz|khz|hz|ГГц|МГц|кГц|Гц|"
                r"мкс|мс|секунд[аыу]?|сек|минут[аыу]?|мин|час[аов]?|ч|"
                r"МВт|кВт|мВт|Вт|кВ|мВ|В|мА|А|kW|MW|mW|W|kV|mV|V|mA|A|"
                r"ГБ|МБ|КБ|байт/с|байт|GB|MB|KB|B|%|°C|°F")
NUMBER = r"[+\-−]?\d+(?:[.,]\d+)?"
ALIASES = {"ГГц": "GHz", "МГц": "MHz", "кГц": "kHz", "Гц": "Hz",
           "ghz": "GHz", "mhz": "MHz", "khz": "kHz", "hz": "Hz",
           "МВт": "MW", "кВт": "kW", "мВт": "mW", "Вт": "W",
           "кВ": "kV", "мВ": "mV", "В": "V", "мА": "mA", "А": "A",
           "Мбит/с": "Mbit/s", "Гбит/с": "Gbit/s", "Кбит/с": "Kbit/s", "кбит/с": "Kbit/s",
           "ГБ": "GB", "МБ": "MB", "КБ": "KB"}


def number(value):
    return format(Decimal(value.replace(",", ".").replace("−", "-")).normalize(), "f")


def quantities(text):
    return {(number(value), ALIASES.get(unit, unit)) for value, unit in
            re.findall(rf"(?<![\w.])({NUMBER})\s*({UNIT_PATTERN})(?!\w)", str(text))}


def ranges(text):
    pattern = rf"(?<![\w.])(?:от\s+)?({NUMBER})\s*(?:до|\.\.\.|…|–|—|-)\s*({NUMBER})\s*({UNIT_PATTERN})(?!\w)"
    return {(number(low), number(high), ALIASES.get(unit, unit))
            for low, high, unit in re.findall(pattern, str(text))}


def atoms(text):
    text = re.sub(r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})\b", " ", str(text))
    text = re.sub(rf"(?<![\w.])({NUMBER})\s*(?:до|\.\.\.|…|–|—|-)\s*({NUMBER})\s*({UNIT_PATTERN})(?!\w)",
                  lambda match: " ".join(match.groups()), str(text))
    return {number(value) for value in re.findall(rf"(?<![\w.])({NUMBER})(?![\w.])", text)}


def comparisons(text):
    operators = {"не менее": "ge", "не более": "le", ">=": "ge", "<=": "le", "≥": "ge", "≤": "le",
                 ">": "gt", "<": "lt", "более": "gt", "менее": "lt"}
    pattern = rf"(не менее|не более|>=|<=|≥|≤|>|<|более|менее)\s*({NUMBER})\s*({UNIT_PATTERN})?(?!\w)"
    return {(operators[operator], number(value), ALIASES.get(unit, unit))
            for operator, value, unit in re.findall(pattern, str(text))}


def date_tokens(text):
    result = set()
    for token in re.findall(r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})\b", str(text)):
        try:
            if "." in token:
                day, month, year = map(int, token.split("."))
            else:
                year, month, day = map(int, token.split("-"))
            result.add(date(year, month, day).isoformat())
        except ValueError:
            result.add("invalid:" + token)
    return result


def conditions(text):
    return {" ".join(value.casefold().split()).split(",", 1)[0] for value in re.findall(
        r"\b(?:если|при условии|только при)\s+([^.;\n]+)", str(text), re.I)}


def constraints_supported(claim, evidence):
    if not atoms(claim).issubset(atoms(evidence)):
        return False
    typed, source_typed = quantities(claim), quantities(evidence)
    if not typed.issubset(source_typed):
        return False
    claim_ranges, source_ranges = ranges(claim), ranges(evidence)
    claim_ops, source_ops = comparisons(claim), comparisons(evidence)
    if not claim_ranges.issubset(source_ranges) or not claim_ops.issubset(source_ops):
        return False
    # Do not silently turn a permitted interval/limit into an observed exact value.
    units = {unit for _, unit in typed}
    if any(unit in units for _, _, unit in source_ranges) and not claim_ranges:
        return False
    if any(unit in units for _, _, unit in source_ops) and not claim_ops:
        return False
    if not claim_ops and any(value in atoms(claim) for _, value, _ in source_ops):
        return False
    if not claim_ranges and any(low in atoms(claim) or high in atoms(claim) for low, high, _ in source_ranges):
        return False
    return date_tokens(claim).issubset(date_tokens(evidence)) and conditions(evidence).issubset(conditions(claim))


def temporal_metadata(text):
    result = {"revisions": [], "valid_from": [], "valid_to": []}
    result["revisions"] = list(dict.fromkeys(value.rstrip(".") for value in re.findall(
        r"\bредакци[яи]\s*[:№-]*\s*([\d.]+)", text, re.I)))
    for key, prefix in (("valid_from", r"действует с|действителен с"), ("valid_to", r"действует до|действителен до")):
        for value in re.findall(rf"(?:{prefix})\s+(\d{{4}}-\d{{2}}-\d{{2}}|\d{{2}}\.\d{{2}}\.\d{{4}})", text, re.I):
            result[key].extend(sorted(token for token in date_tokens(value) if not token.startswith("invalid:")))
    return result
