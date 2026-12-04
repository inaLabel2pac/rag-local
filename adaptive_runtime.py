"""Hardware-aware local Ollama execution with bounded, visible recovery policies."""
from contextvars import ContextVar
from dataclasses import replace
import copy
import threading
import time
from contextlib import contextmanager

import config
from hardware_detector import _memory, _nvidia_gpu
from hardware_profiles import resolve_profile
from local_transport import local_session, validate_local_url
from runtime_policy import canonical_model, choose_plan

_LOCK = threading.RLock()
_STATUS_LOCK = threading.Lock()
_CPU_ONLY = set()
_OWNED = {}
_LATEST = {}
_REPORT = ContextVar("adaptive_runtime_report", default=None)


@contextmanager
def _execution_slot():
    from pipeline_control import current_control
    control = current_control()
    while not _LOCK.acquire(timeout=.1):
        if control:
            control.check()
    try:
        if control:
            control.check()
        yield
    finally:
        _LOCK.release()


def reset_request_report():
    _REPORT.set(None)


def request_report():
    return copy.deepcopy(_REPORT.get())


def runtime_status():
    with _STATUS_LOCK:
        return {"enabled": config.HARDWARE_ADAPTATION, "model_policy": config.LLM_MODEL_POLICY,
                "cpu_fallback_active": config.OLLAMA_URL in _CPU_ONLY,
                "last_execution": copy.deepcopy(_LATEST.get(config.OLLAMA_URL))}


def _record(report):
    _REPORT.set(copy.deepcopy(report))
    with _STATUS_LOCK:
        _LATEST[config.OLLAMA_URL] = copy.deepcopy(report)


def _get_models(session, path, required=False):
    try:
        response = session.get(config.OLLAMA_URL + path, timeout=5)
        response.raise_for_status()
        values = response.json().get("models", [])
        if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
            raise ValueError("Некорректный список моделей Ollama")
        return values
    except Exception:
        if required:
            raise
        return []


def _is_oom(message):
    return any(marker in message.lower() for marker in (
        "out of memory", "not enough memory", "insufficient memory", "unable to allocate",
        "failed to allocate", "requires more system memory", "cuda_error_out_of_memory"))


def _gpu_error(message):
    return _is_oom(message) or any(marker in message.lower() for marker in (
        "cuda", "cublas", "vulkan", "metal", "rocm", "hip error", "gpu", "device lost"))


def _unload_owned(session, endpoint, names, deadline, warnings):
    for name in sorted(names):
        response = session.post(endpoint + "/api/generate", json={"model": name, "keep_alive": 0},
                                timeout=max(0.1, min(15, deadline - time.monotonic())))
        if response.status_code != 200:
            raise RuntimeError(f"Не удалось выгрузить ранее использованную модель {name}; новая модель не загружается")
        _OWNED.get(endpoint, set()).discard(name)
        warnings.append(f"Выгружена ранее использованная приложением модель: {name}.")


def execute(payload, session=None, path="/api/chat", hardware=None, fixed_model=False,
            installed=None, force_backend=None):
    """Use at most three inference attempts; never pull models or unload foreign ones.

    Serialized planning covers model inspection, memory guard, unloading and retry.
    Network errors/timeouts and ordinary HTTP errors are never replayed here.
    """
    if path not in {"/api/chat", "/api/generate"}:
        raise ValueError("Неизвестный генеративный endpoint")
    reset_request_report()
    validate_local_url(config.OLLAMA_URL)
    if session is None:
        with local_session() as local:
            return execute(payload, local, path, hardware, fixed_model, installed, force_backend)
    if not config.HARDWARE_ADAPTATION:
        from pipeline_control import current_control
        if current_control():
            from cancellable_inference import post_inference
            return post_inference(config.OLLAMA_URL + path, payload, config.LLM_TIMEOUT, current_control())
        return session.post(config.OLLAMA_URL + path, json=payload, timeout=config.LLM_TIMEOUT)
    started = time.monotonic()
    deadline = started + config.LLM_TIMEOUT
    with _execution_slot():
        warnings, attempts, excluded = [], [], set()
        report = {"state": "planning", "attempts": attempts, "warnings": warnings}
        try:
            if time.monotonic() >= deadline:
                raise RuntimeError("Исчерпан бюджет времени ожидания аппаратной адаптации")
            hw = hardware or config.get_hardware_info()
            if hardware is None:
                total, available = _memory()
                hw = replace(hw, memory_total_mb=total or hw.memory_total_mb,
                             memory_available_mb=available)
                if any(gpu.vendor == "nvidia" for gpu in hw.gpus):
                    gpu = _nvidia_gpu()
                    if gpu:
                        hw = replace(hw, gpus=tuple(value for value in hw.gpus if value.vendor != "nvidia") + (gpu,))
            profile = resolve_profile(config.HARDWARE_PROFILE, hw)
            report["hardware"] = {"cpu": hw.cpu, "system": hw.system, "machine": hw.machine,
                                  "ram_available_mb": hw.memory_available_mb,
                                  "logical_cores": hw.logical_cores, "physical_cores": hw.physical_cores}
            if force_backend == "gpu":
                # Only the explicit calibration CLI tries a detected accelerator
                # outside AUTO's conservative backend selection.
                vendor_profiles = {"nvidia": "NVIDIA_GPU", "intel": "INTEL_IGPU", "amd": "AMD_GPU"}
                detected = next((vendor_profiles[gpu.vendor] for gpu in hw.gpus if gpu.vendor in vendor_profiles), None)
                if detected:
                    profile = resolve_profile(detected, hw)
            models = installed if installed is not None else _get_models(session, "/api/tags", required=True)
            residents = _get_models(session, "/api/ps")
            configured = payload.get("model", config.LLM_MODEL)
            policy = "FIXED" if fixed_model else config.LLM_MODEL_POLICY
            cpu_only = (force_backend == "cpu" or (force_backend is None and (
                config.OLLAMA_URL in _CPU_ONLY or payload.get("options", {}).get("num_gpu") == 0)))
            if force_backend is None and config.OLLAMA_URL in _CPU_ONLY:
                warnings.append("CPU fallback активен после ошибки/неподтверждённого GPU offload до перезапуска процесса.")
            max_size, preferred_retry = None, None
            for attempt in range(3):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Исчерпан бюджет времени аппаратной адаптации")
                if hardware is None:
                    total, available = _memory()
                    hw = replace(hw, memory_total_mb=total or hw.memory_total_mb,
                                 memory_available_mb=available)
                plan = choose_plan(hw, profile, models, configured, config.LLM_MODEL_CANDIDATES,
                                   payload.get("options", {}), policy, config.HARDWARE_RAM_RESERVE_MB,
                                   config.HARDWARE_MEMORY_GUARD, cpu_only, residents, excluded, max_size)
                if preferred_retry:
                    # Preserve the selected model for a GPU→CPU retry when RAM permits.
                    try:
                        plan = choose_plan(hw, profile, models, preferred_retry, [], payload.get("options", {}),
                                           "FIXED", config.HARDWARE_RAM_RESERVE_MB, config.HARDWARE_MEMORY_GUARD,
                                           True, residents)
                    except RuntimeError:
                        if policy == "FIXED":
                            raise
                        warnings.append("Исходная модель не проходит CPU memory guard; выбрана меньшая доступная модель.")
                    preferred_retry = None
                if force_backend == "gpu" and plan.backend != "gpu-auto":
                    raise RuntimeError("GPU-профиль/оборудование не подтверждают даже попытку GPU offload")
                if force_backend is None and not cpu_only and plan.backend == "gpu-auto" and config.HARDWARE_BENCHMARK_FILE.exists():
                    from hardware_benchmark import benchmark_key, read_preference
                    try:
                        version_response = session.get(config.OLLAMA_URL + "/api/version", timeout=5)
                        version_response.raise_for_status()
                        version = version_response.json().get("version")
                        key = benchmark_key(hw, version, plan.digest, plan.num_ctx, plan.num_thread)
                        if version and plan.digest and read_preference(config.HARDWARE_BENCHMARK_FILE, key) == "cpu":
                            plan = replace(plan, backend="cpu")
                            warnings.append("Совпадающий локальный benchmark предпочёл CPU вместо GPU.")
                    except Exception:
                        pass  # Missing/stale measurements never prove acceleration.
                show = session.post(config.OLLAMA_URL + "/api/show", json={"model": plan.model}, timeout=10)
                show.raise_for_status()
                details = show.json()
                capabilities = details.get("capabilities", [])
                if capabilities and "completion" not in capabilities:
                    raise RuntimeError(f"Модель {plan.model} не поддерживает генерацию текста")
                if not capabilities and canonical_model(plan.model) != canonical_model(configured):
                    raise RuntimeError("Автоматическая замена требует подтверждённой completion capability /api/show")
                if not capabilities:
                    warnings.append("Ollama не сообщила capabilities; используется только явно указанная модель.")
                limits = [value for key, value in details.get("model_info", {}).items()
                          if key.endswith(".context_length") and isinstance(value, int)]
                if limits and plan.num_ctx > min(limits):
                    raise RuntimeError("Запрошенный контекст превышает окно модели; уменьшите контекст явно")
                gpu_layers = -1
                if plan.backend == "gpu-auto":
                    free = max((gpu.memory_available_mb for gpu in hw.gpus
                                if gpu.memory_available_mb is not None), default=None)
                    if free is not None:
                        resident_vram = max((entry.get("size_vram", 0) / (1024 * 1024) for entry in residents
                                             if entry.get("digest") == plan.digest and plan.digest), default=0)
                        budget = max(0, free - config.HARDWARE_VRAM_RESERVE_MB) + resident_vram
                        blocks = [value for key, value in details.get("model_info", {}).items()
                                  if key.endswith(".block_count") and type(value) is int and value > 0]
                        if plan.estimated_memory_mb and budget < plan.estimated_memory_mb:
                            gpu_layers = (min(blocks) * budget // plan.estimated_memory_mb) if blocks else 0
                            gpu_layers = int(gpu_layers)
                            if gpu_layers <= 0:
                                if force_backend == "gpu":
                                    raise RuntimeError("Недостаточно свободной VRAM для безопасной попытки offload")
                                plan = replace(plan, backend="cpu")
                                warnings.append("Свободной VRAM недостаточно; генерация направлена на CPU до загрузки модели.")
                            else:
                                warnings.append(f"Оценка VRAM ограничила offload до {gpu_layers} слоёв; это не гарантия отсутствия OOM.")
                owned = _OWNED.setdefault(config.OLLAMA_URL, set())
                _unload_owned(session, config.OLLAMA_URL, owned - {plan.model}, deadline, warnings)
                outgoing = copy.deepcopy(payload)
                outgoing["model"] = plan.model
                outgoing["options"] = {**payload.get("options", {}), "num_ctx": plan.num_ctx,
                                       "num_predict": plan.num_predict, "num_thread": plan.num_thread,
                                       "num_gpu": 0 if plan.backend == "cpu" else gpu_layers}
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Исчерпан бюджет времени до запуска inference")
                owned.add(plan.model)
                attempt_report = {**plan.to_dict(), "num_gpu": outgoing["options"]["num_gpu"]}
                attempts.append(attempt_report)
                report.update({"state": "running", "selected_model": plan.model, "plan": attempt_report.copy()})
                _record(report)
                from pipeline_control import current_control
                control = current_control()
                if control:
                    from cancellable_inference import post_inference
                    response = post_inference(config.OLLAMA_URL + path, outgoing, remaining, control)
                else:
                    response = session.post(config.OLLAMA_URL + path, json=outgoing, timeout=remaining)
                attempt_report["http_status"] = response.status_code
                if response.status_code == 200:
                    loaded = _get_models(session, "/api/ps")
                    actual = next((entry for entry in loaded if canonical_model(entry.get("name", "")) ==
                                   canonical_model(plan.model)), {})
                    if plan.digest and actual.get("digest") and actual["digest"] != plan.digest:
                        raise RuntimeError("Digest генеративной модели изменился во время запроса; результат не принимается")
                    offload = actual.get("size_vram")
                    observed = ("gpu-offload" if isinstance(offload, (int, float)) and offload > 0 else
                                "cpu" if offload == 0 and actual else "unconfirmed")
                    if plan.backend == "cpu" and observed == "gpu-offload":
                        raise RuntimeError("Ollama не выполнила num_gpu=0; CPU fallback не подтверждён")
                    if plan.backend == "gpu-auto" and observed != "gpu-offload":
                        warnings.append("GPU offload не подтверждён /api/ps; ускорение GPU не заявляется.")
                        if observed == "cpu":
                            _CPU_ONLY.add(config.OLLAMA_URL)
                    if canonical_model(plan.model) != canonical_model(configured):
                        warnings.append(f"Аппаратная адаптация выбрала установленную модель {plan.model} вместо {configured}.")
                    report.update({"state": "completed", "actual_backend": observed,
                                   "memory_snapshot": {"ram_available_mb": hw.memory_available_mb,
                                                       "ollama_size_bytes": actual.get("size"),
                                                       "ollama_vram_bytes": offload},
                                   "elapsed_ms": round((time.monotonic() - started) * 1000, 3)})
                    _record(report)
                    return response
                error = response.text[:2000]
                if response.status_code < 500 or attempt == 2:
                    report["state"] = "failed"
                    _record(report)
                    return response
                if plan.backend == "gpu-auto" and _gpu_error(error):
                    _CPU_ONLY.add(config.OLLAMA_URL)
                    cpu_only, preferred_retry = True, plan.model
                    warnings.append("Ошибка GPU/OOM: повтор на CPU; GPU отключена для генерации до перезапуска процесса.")
                    _unload_owned(session, config.OLLAMA_URL, {plan.model}, deadline, warnings)
                    residents = _get_models(session, "/api/ps")
                    continue
                if _is_oom(error) and policy == "AUTO":
                    excluded.add(plan.model)
                    selected = next(entry for entry in models if entry["name"] == plan.model)
                    max_size = selected.get("size", 0)
                    preferred_retry = None
                    warnings.append("OOM на CPU: допускается только меньшая установленная модель, без сокращения запроса.")
                    _unload_owned(session, config.OLLAMA_URL, {plan.model}, deadline, warnings)
                    residents = _get_models(session, "/api/ps")
                    continue
                report["state"] = "failed"
                _record(report)
                return response
        except Exception as error:
            report.update({"state": "blocked_or_failed", "error": str(error)})
            _record(report)
            raise
    raise RuntimeError("Исчерпаны попытки аппаратной адаптации")
