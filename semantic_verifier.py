"""Optional independent CPU NLI using an explicit local safetensors model only."""
from functools import lru_cache
from pathlib import Path
import math
import threading

_LOCK = threading.Lock()
LABELS = {"entailment", "neutral", "contradiction"}


def decision_from_scores(scores, threshold=0.9):
    """Model softmax values are not calibrated probabilities of factual truth."""
    if (set(scores) != LABELS or not 0.5 <= threshold <= 1
            or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   or not 0 <= value <= 1 for value in scores.values())
            or abs(sum(scores.values()) - 1) > 0.01):
        return {"status": "unavailable", "reason": "invalid_label_scores"}
    label = max(scores, key=scores.get)
    return {"status": label if scores[label] >= threshold else "neutral",
            "reason": "model_prediction"}


@lru_cache(maxsize=1)
def _load_model(directory):
    path = Path(directory).expanduser().resolve()
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("Локальная NLI-модель отсутствует")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False, use_safetensors=True).to("cpu").eval()
    labels = {int(key): str(value).casefold() for key, value in model.config.id2label.items()}
    if set(labels.values()) != LABELS or len(labels) != 3:
        raise ValueError("NLI id2label должен явно задавать entailment/neutral/contradiction")
    return tokenizer, model, labels, torch


def verify_claim(premise, claim, model_dir, threshold=0.9, max_tokens=512):
    if not model_dir:
        return {"status": "unavailable", "reason": "not_configured"}
    if not premise or not claim or len(premise) + len(claim) > 24000:
        return {"status": "unavailable", "reason": "invalid_input_size"}
    try:
        with _LOCK:
            tokenizer, model, labels, torch = _load_model(str(model_dir))
            encoded = tokenizer(str(premise), str(claim), return_tensors="pt", truncation=False)
            model_limit = min(max_tokens, getattr(model.config, "max_position_embeddings", max_tokens))
            if encoded["input_ids"].shape[-1] > model_limit:
                return {"status": "unavailable", "reason": "context_overflow"}
            with torch.inference_mode():
                values = torch.softmax(model(**encoded).logits, dim=-1)[0].tolist()
            return decision_from_scores({labels[i]: value for i, value in enumerate(values)}, threshold)
    except Exception as error:
        # Fail closed to extractive evidence; never invoke the answering LLM as verifier.
        return {"status": "unavailable", "reason": str(error)}
