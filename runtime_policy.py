"""Pure, conservative generation planning. Memory estimates are not OOM guarantees."""
from dataclasses import asdict, dataclass
import math
import re


def canonical_model(name):
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"


def parameter_billions(entry):
    details = entry.get("details") or {}
    value = str(details.get("parameter_size", ""))
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([BM])\s*", value, re.I)
    if match:
        return float(match[1]) / (1000 if match[2].upper() == "M" else 1)
    match = re.search(r":(\d+(?:\.\d+)?)b(?:-|$)", entry.get("name", ""), re.I)
    return float(match[1]) if match else None


def estimate_memory_mb(entry, context_tokens):
    size = entry.get("size")
    if type(size) not in (int, float) or not math.isfinite(size) or size <= 0:
        return None
    # Weight overhead + fixed runtime allowance + conservative KV estimate.
    # Architecture/precision dependent; runtime may still reject an allocation.
    return math.ceil(size / (1024 * 1024) * 1.25 + 512 + context_tokens * 0.25)


@dataclass(frozen=True)
class GenerationPlan:
    model: str
    digest: str | None
    profile: str
    backend: str
    num_ctx: int
    num_predict: int
    num_thread: int
    estimated_memory_mb: int | None
    available_memory_mb: int | None
    reserve_mb: int
    reason: str
    quantization: str | None = None
    parameter_size: str | None = None

    def to_dict(self):
        return asdict(self)


def choose_plan(hardware, profile, installed, configured_model, candidates, options,
                policy="AUTO", reserve_mb=2048, memory_guard=True, cpu_only=False,
                residents=(), excluded=(), max_model_size=None):
    if policy not in {"AUTO", "FIXED"}:
        raise RuntimeError("RAG_MODEL_POLICY должен быть AUTO или FIXED")
    allowed = {canonical_model(configured_model)}
    if policy == "AUTO":
        allowed.update(canonical_model(name) for name in candidates)
    # Callers already applied profile defaults. A later pressure-driven profile
    # change must not silently shrink a request's window and truncate evidence.
    context = int(options.get("num_ctx", profile.context_tokens))
    predict = min(int(options.get("num_predict", profile.generation_tokens)), profile.generation_tokens)
    if not 1 <= context <= 131072 or predict <= 0 or reserve_mb < 0:
        raise RuntimeError("Некорректный контекст или лимит генерации")
    available = hardware.memory_available_mb
    target = 1.7 if profile.name == "CPU_LITE" else 4 if profile.name == "CPU_BALANCED" else 8
    configured_entry = next((entry for entry in installed
                             if canonical_model(entry.get("name", "")) == canonical_model(configured_model)),
                            {"name": configured_model})
    configured_parameters = parameter_billions(configured_entry)
    configured_size = configured_entry.get("size")
    if configured_parameters is not None:
        target = min(target, configured_parameters)
    gpu_vendor = {"NVIDIA_GPU": "nvidia", "AMD_GPU": "amd", "INTEL_IGPU": "intel"}.get(profile.name)
    can_try_gpu = (gpu_vendor and any(gpu.vendor == gpu_vendor for gpu in hardware.gpus)) or (
        profile.name == "APPLE_SILICON" and hardware.system == "Darwin" and hardware.machine.lower() in {"arm64", "aarch64"})
    backend = "gpu-auto" if can_try_gpu and not cpu_only else "cpu"
    eligible = []
    for entry in installed:
        name = entry.get("name", "")
        if not name or canonical_model(name) not in allowed or name in excluded:
            continue
        size = entry.get("size", 0)
        parameters = parameter_billions(entry)
        if canonical_model(name) != canonical_model(configured_model):
            if (isinstance(configured_size, (int, float)) and isinstance(size, (int, float))
                    and size > configured_size):
                continue
            if configured_parameters is not None and (parameters is None or parameters > configured_parameters):
                continue
            if configured_parameters is None and (not isinstance(configured_size, (int, float))
                                                  or not isinstance(size, (int, float)) or size > configured_size):
                continue
        if max_model_size is not None and (not isinstance(size, (int, float)) or size >= max_model_size):
            continue
        estimate = estimate_memory_mb(entry, context)
        # Credit only the selected model's already-resident CPU allocation.
        credit = 0
        for resident in residents:
            if (resident.get("digest") and resident.get("digest") == entry.get("digest")
                    and isinstance(resident.get("size"), (int, float))
                    and isinstance(resident.get("size_vram", 0), (int, float))):
                credit = max(credit, max(0, resident["size"] - resident.get("size_vram", 0)) / (1024 * 1024))
        budget = max(0, (available or 0) - reserve_mb) + min(credit, estimate or 0)
        if memory_guard and (estimate is None or available is None or estimate > budget):
            continue
        rank = (abs((parameters if parameters is not None else target) - target),
                canonical_model(name) != canonical_model(configured_model), estimate or math.inf, name)
        eligible.append((rank, entry, estimate))
    if not eligible:
        raise RuntimeError("Нет установленной разрешённой модели, подходящей по оценке RAM. "
                           "Ничего не скачивается; выберите меньшую локальную модель или освободите память.")
    _, chosen, estimate = min(eligible, key=lambda value: value[0])
    return GenerationPlan(
        chosen["name"], chosen.get("digest"), profile.name, backend, context, predict,
        max(1, min(int(options.get("num_thread", profile.cpu_threads)), profile.cpu_threads,
                   hardware.physical_cores or hardware.logical_cores or 1, hardware.logical_cores or 1)),
        estimate, available, reserve_mb,
        "AUTO: установленная модель по профилю и оценке RAM" if policy == "AUTO" else "FIXED: указанная модель с проверкой RAM",
        (chosen.get("details") or {}).get("quantization_level"),
        (chosen.get("details") or {}).get("parameter_size"))
