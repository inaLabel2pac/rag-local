"""Best-effort hardware inventory with no mandatory third-party dependencies."""
from __future__ import annotations

import json
import csv
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GPUInfo:
    vendor: str
    name: str = "unknown"
    memory_total_mb: int | None = None
    kind: str = "unknown"
    detection: str = "unknown"
    memory_available_mb: int | None = None
    driver_version: str | None = None


@dataclass(frozen=True)
class HardwareInfo:
    system: str
    machine: str
    cpu: str
    logical_cores: int
    physical_cores: int | None
    instruction_flags: tuple[str, ...] = ()
    memory_total_mb: int | None = None
    memory_available_mb: int | None = None
    gpus: tuple[GPUInfo, ...] = field(default_factory=tuple)
    backends: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self):
        return asdict(self)


def _read_cpu_flags():
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith(("flags", "features")) and ":" in line:
                return tuple(sorted(set(line.split(":", 1)[1].split())))
    except OSError:
        pass
    if platform.system() == "Windows":
        try:
            import ctypes
            features = (("avx", 39), ("avx2", 40))
            return tuple(name for name, flag in features
                         if ctypes.windll.kernel32.IsProcessorFeaturePresent(flag))
        except (AttributeError, OSError):
            pass
    return ()


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith(("model name", "hardware")) and ":" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _memory():
    try:
        import psutil  # optional; the application does not require psutil
        data = psutil.virtual_memory()
        return data.total // (1024 * 1024), data.available // (1024 * 1024)
    except (ImportError, AttributeError, OSError):
        pass
    if platform.system() == "Windows":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                            ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                            ("extended", ctypes.c_ulonglong)]

            data = MemoryStatus()
            data.length = ctypes.sizeof(data)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
                return data.total // (1024 * 1024), data.available // (1024 * 1024)
        except (AttributeError, OSError):
            pass
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(value.strip().split()[0]) // 1024
        return values.get("MemTotal"), values.get("MemAvailable")
    except (OSError, ValueError, IndexError):
        return None, None


def _nvidia_gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=False,
        )
        if result.returncode != 0:
            return None
        line = next((line for line in result.stdout.splitlines() if line.strip()), "")
        values = next(csv.reader([line]))
        name, memory = (values + ["", ""])[:2]
        free = values[2].strip() if len(values) > 2 else ""
        driver = values[3].strip() if len(values) > 3 else None
        return GPUInfo("nvidia", name.strip() or "unknown",
                       int(memory.strip()) if memory.strip().isdigit() else None,
                       "discrete", "nvidia-smi", int(free) if free.isdigit() else None, driver)
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        return None


def _linux_gpus():
    found = []
    for device in Path("/sys/class/drm").glob("card[0-9]/device"):
        try:
            vendor_id = (device / "vendor").read_text().strip().lower()
        except OSError:
            continue
        vendor = {"0x8086": "intel", "0x1002": "amd", "0x1022": "amd",
                  "0x10de": "nvidia"}.get(vendor_id)
        if not vendor:
            continue
        try:
            name = (device / "uevent").read_text(errors="replace").splitlines()
            name = next((row.split("=", 1)[1] for row in name if row.startswith("DRIVER=")), vendor)
        except OSError:
            name = vendor
        # iGPU/shared memory is deliberately not represented as dedicated VRAM.
        kind = "integrated" if vendor == "intel" else "unknown"
        gpu = GPUInfo(vendor, name, None, kind, "sysfs")
        if gpu not in found:
            found.append(gpu)
    return found


def _windows_gpus():
    executable = shutil.which("powershell") or shutil.which("pwsh")
    if not executable:
        return []
    try:
        result = subprocess.run(
            [executable, "-NoProfile", "-NonInteractive", "-Command",
             "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=3, check=False)
        if result.returncode:
            return []
        records = json.loads(result.stdout)
        if isinstance(records, dict):
            records = [records]
        found = []
        for record in records if isinstance(records, list) else []:
            name = record.get("Name", "")
            lowered = name.lower()
            vendor = next((vendor for vendor, markers in (
                ("intel", ("intel",)), ("nvidia", ("nvidia",)), ("amd", ("amd", "radeon")))
                if any(marker in lowered for marker in markers)), None)
            if vendor:
                integrated = vendor == "intel" and any(marker in lowered for marker in ("uhd", "iris", "hd graphics"))
                found.append(GPUInfo(vendor, name, kind="integrated" if integrated else "unknown",
                                     detection="windows-cim", driver_version=record.get("DriverVersion")))
        return found
    except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError):
        return []


def detect_hardware():
    """Return an inventory; failed probes are omitted rather than fatal."""
    memory_total, memory_available = _memory()
    try:
        import psutil
        physical_cores = psutil.cpu_count(logical=False)
    except (ImportError, AttributeError, OSError):
        physical_cores = None
    gpus = (_linux_gpus() if platform.system() == "Linux" else
            _windows_gpus() if platform.system() == "Windows" else [])
    nvidia = _nvidia_gpu()
    if nvidia:
        gpus = [gpu for gpu in gpus if gpu.vendor != "nvidia"] + [nvidia]
    backends = []
    if shutil.which("ollama"):
        backends.append("ollama")
    if shutil.which("vulkaninfo"):
        backends.append("vulkan")
    if shutil.which("sycl-ls"):
        backends.append("sycl")
    if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        backends.append("metal")
    return HardwareInfo(
        system=platform.system(), machine=platform.machine(),
        cpu=_cpu_name(),
        logical_cores=(getattr(os, "process_cpu_count", os.cpu_count)() or os.cpu_count() or 1), physical_cores=physical_cores,
        instruction_flags=_read_cpu_flags(), memory_total_mb=memory_total,
        memory_available_mb=memory_available, gpus=tuple(gpus),
        backends=tuple(backends),
    )


if __name__ == "__main__":
    print(json.dumps(detect_hardware().to_dict(), ensure_ascii=False, indent=2))
