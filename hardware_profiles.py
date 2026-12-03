"""Conservative, deterministic runtime limits for supported hardware profiles."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from hardware_detector import HardwareInfo, detect_hardware

PROFILES = {"AUTO", "CPU_LITE", "CPU_BALANCED", "INTEL_IGPU", "AMD_GPU",
            "NVIDIA_GPU", "APPLE_SILICON"}


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    reason: str
    cpu_threads: int
    context_tokens: int
    generation_tokens: int
    max_parallel_models: int = 1

    def to_dict(self):
        return asdict(self)


def resolve_profile(requested="AUTO", hardware: HardwareInfo | None = None):
    """Select conservative limits; GPU vendor detection alone never implies speed."""
    requested = (requested or "AUTO").upper()
    if requested not in PROFILES:
        raise ValueError(f"Неизвестный hardware profile: {requested}")
    hw = hardware or detect_hardware()
    ram = hw.memory_available_mb or hw.memory_total_mb or 0
    if requested == "AUTO":
        nvidia = any(g.vendor == "nvidia" and g.memory_total_mb for g in hw.gpus)
        amd = any(g.vendor == "amd" for g in hw.gpus)
        intel = any(g.vendor == "intel" and g.kind == "integrated" for g in hw.gpus)
        if hw.system == "Darwin" and hw.machine.lower() in {"arm64", "aarch64"}:
            name = "APPLE_SILICON"
        elif nvidia:
            name = "NVIDIA_GPU"
        elif amd and "rocm" in hw.backends:
            name = "AMD_GPU"
        elif intel and "sycl" in hw.backends:
            name = "INTEL_IGPU"
        else:
            name = "CPU_LITE" if ram and ram < 10 * 1024 else "CPU_BALANCED"
        reason = f"AUTO: conservative profile based on detected inventory (available RAM={ram or 'unknown'} MiB)"
    else:
        name, reason = requested, "explicitly selected"

    threads = max(1, min(hw.logical_cores or 1, 8))
    if name == "CPU_LITE":
        return RuntimeProfile(name, reason, min(threads, 4), 2048, 1600)
    if name == "CPU_BALANCED":
        return RuntimeProfile(name, reason, threads, 4096, 3000)
    if name in {"INTEL_IGPU", "AMD_GPU", "NVIDIA_GPU", "APPLE_SILICON"}:
        # These are upper bounds only; a runtime/backend must independently confirm support.
        ram_limit = 8192 if ram and ram < 16 * 1024 else 16384
        return RuntimeProfile(name, reason, threads, ram_limit, 5000)
    raise AssertionError(name)


def profile_from_environment(hardware=None):
    import os
    return resolve_profile(os.environ.get("RAG_HARDWARE_PROFILE", "AUTO"), hardware)
