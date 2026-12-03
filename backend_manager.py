"""Backend capability reporting and explicit safe fallback policy."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from hardware_detector import HardwareInfo, detect_hardware


@dataclass(frozen=True)
class BackendStatus:
    name: str
    detected: bool
    usable: bool
    detail: str


def backend_status(hardware: HardwareInfo | None = None):
    hw = hardware or detect_hardware()
    present = set(hw.backends)
    statuses = [BackendStatus("cpu", True, True, "CPU retrieval fallback доступен")]
    for name in ("ollama", "vulkan", "sycl", "metal", "rocm"):
        detected = name in present
        # Executable/platform discovery is not proof that a daemon, driver, model,
        # or compatible accelerator is actually operational.
        statuses.append(BackendStatus(
            name, detected, False,
            "Обнаружена команда/platform; работоспособность и совместимость не проверены"
            if detected else "Не обнаружен; совместимость не подтверждена"))
    return [asdict(item) for item in statuses]


def select_available_backend(preferred, available):
    """Return preferred backend or CPU; never claim an unavailable accelerator worked."""
    available = set(available)
    if preferred in available:
        return preferred
    if "cpu" in available:
        return "cpu"
    raise RuntimeError(f"Backend {preferred!r} недоступен и CPU fallback отсутствует")


def get_backend_report(hardware=None):
    hw = hardware or detect_hardware()
    from adaptive_runtime import runtime_status
    runtime = runtime_status()
    statuses = backend_status(hw)
    execution = runtime.get("last_execution") or {}
    if execution.get("state") == "completed":
        for item in statuses:
            if item["name"] == "ollama":
                item.update({"usable": True, "detail": "Последний генеративный вызов успешен; это не live health-check"})
    return {"hardware": hw.to_dict(), "backends": statuses, "runtime": runtime}
