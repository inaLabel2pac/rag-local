"""Explicit local Ollama model inspection and warm-up; never pulls models."""
from __future__ import annotations

import threading
from local_transport import local_session, validate_local_url

import config

_MODEL_LOCK = threading.Lock()


def _validate_local_endpoint():
    validate_local_url(config.OLLAMA_URL)


def _session():
    return local_session()


def list_local_models(session=None):
    """List installed Ollama models. A missing server/model is never downloaded."""
    _validate_local_endpoint()
    if session is None:
        with _session() as local:
            return list_local_models(local)
    response = session.get(f"{config.OLLAMA_URL}/api/tags", timeout=5)
    response.raise_for_status()
    return response.json().get("models", [])


def model_is_installed(model, models=None, session=None):
    installed = models if models is not None else list_local_models(session=session)
    names = {entry.get("name", "") for entry in installed if isinstance(entry, dict)}
    return model in names or model + ":latest" in names


def warm_local_model(model=None, keep_alive=None, num_ctx=None, session=None):
    """Warm an already installed model on explicit request; does not start downloads."""
    _validate_local_endpoint()
    model = model or config.LLM_MODEL
    if session is None:
        with _session() as local:
            return warm_local_model(model, keep_alive, num_ctx, local)
    installed = list_local_models(session)
    if not model_is_installed(model, models=installed):
        return {"warmed": False, "reason": "model_not_installed", "model": model}
    with _MODEL_LOCK:
        from adaptive_runtime import execute, request_report
        response = execute(
            {"model": model, "prompt": "", "stream": False,
             "keep_alive": config.LLM_KEEP_ALIVE if keep_alive is None else keep_alive,
             "options": config.llm_options(num_ctx=num_ctx, num_predict=1)},
            session=session, path="/api/generate", fixed_model=True, installed=installed)
        response.raise_for_status()
    return {"warmed": True, "model": model, "runtime": request_report()}
