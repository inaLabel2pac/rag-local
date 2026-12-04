"""Whole-block context budgeting including history, schema and output reservation."""
import copy
from contextvars import ContextVar
from functools import lru_cache
import html
import json
import re

CONTEXT_MARKER = "{{RAG_DOCUMENT_CONTEXT}}"
_LAST = ContextVar("context_budget", default=None)


class ContextBudgetExceeded(RuntimeError):
    pass


def reset_budget_report():
    _LAST.set(None)


def budget_report():
    return copy.deepcopy(_LAST.get())


@lru_cache(maxsize=1)
def _tokenizer(directory):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)


def token_count(value, tokenizer_dir=""):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if tokenizer_dir:
        return len(_tokenizer(tokenizer_dir).encode(text, add_special_tokens=False))
    # Deliberately conservative fallback, not an asserted exact model tokenizer.
    return len(text.encode("utf-8"))


def document_blocks(hits):
    result = []
    for sid, hit in enumerate(hits, 1):
        meta = hit.get("meta", {})
        rendered = (f'<source id="{sid}" file="{html.escape(str(meta.get("source", "")), quote=True)}" '
                    f'page="{meta.get("page", 0)}" section="{html.escape(str(meta.get("section", "")), quote=True)}">\n'
                    f'{hit["text"]}\n</source>')
        result.append({"id": sid, "text": hit["text"], "rendered": rendered,
                       "identity": (meta.get("source"), meta.get("page"), hit["text"]),
                       "priority": 2 if hit.get("targeted_gap_retrieval") else 1,
                       "required": bool(re.search(r"\bне\b|нельзя|запрещ|предупреж|опасн|при условии|только при|откат",
                                                   hit["text"], re.I))})
    return result


def optimize_payload(payload, blocks=None, safety_tokens=128, min_output=256, tokenizer_dir=""):
    result = copy.deepcopy(payload)
    messages = result.get("messages", [])
    context = int(result["options"]["num_ctx"])
    requested_output = int(result["options"]["num_predict"])
    minimum = min(requested_output, min_output)
    if context <= 0 or requested_output <= 0 or safety_tokens < 0:
        raise ContextBudgetExceeded("Некорректный бюджет контекста")
    original_blocks = list(blocks or [])
    retained, seen = [], set()
    for block in original_blocks:
        identity = block.get("identity", block["rendered"])
        if identity not in seen:
            retained.append(block)
            seen.add(identity)
    dropped_history = 0

    def render():
        rendered = copy.deepcopy(messages)
        text = "\n\n".join(block["rendered"] for block in retained)
        if blocks is not None:
            if not any(CONTEXT_MARKER in str(message.get("content", "")) for message in rendered):
                raise ContextBudgetExceeded("Отсутствует маркер документального контекста")
            for message in rendered:
                message["content"] = str(message.get("content", "")).replace(CONTEXT_MARKER, text)
        body = {"messages": rendered, "format": result.get("format"), "think": result.get("think", False)}
        return rendered, token_count(body, tokenizer_dir) + safety_tokens

    try:
        rendered, used = render()
        while used + requested_output > context:
            # Never drop system instructions or the current final message.
            history = next((index for index, message in enumerate(messages[:-1])
                            if message.get("role") != "system"), None)
            if history is not None:
                messages.pop(history)
                dropped_history += 1
                while history < len(messages) - 1 and messages[history].get("role") == "assistant":
                    messages.pop(history)
                    dropped_history += 1
            else:
                choices = [index for index in range(len(retained)) if not retained[index].get("required")]
                removable = min(choices, key=lambda index: (retained[index].get("priority", 1), -index)) if choices else None
                if removable is None or len(retained) <= 1:
                    break
                retained.pop(removable)
            rendered, used = render()
        if used + minimum > context:
            raise ContextBudgetExceeded("Системный промпт, schema и обязательные основания не помещаются; контекст не обрезается")
        output = min(requested_output, context - used)
        result["messages"] = rendered
        result["options"]["num_predict"] = output
        report = {"method": "local_tokenizer" if tokenizer_dir else "utf8_conservative_bound",
                  "context_tokens": context, "input_with_margin": used, "reserved_output": output,
                  "kept_source_ids": [block["id"] for block in retained],
                  "dropped_source_ids": [block["id"] for block in original_blocks if block not in retained],
                  "dropped_history_messages": dropped_history, "status": "fits"}
        _LAST.set(report)
        return result
    except Exception as error:
        _LAST.set({"status": "rejected", "context_tokens": context, "reason": str(error)})
        if isinstance(error, ContextBudgetExceeded):
            raise
        raise ContextBudgetExceeded(f"Невозможно безопасно оценить контекст: {error}") from error
