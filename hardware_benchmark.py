"""Explicit local Ollama calibration. Never invoked automatically and never pulls models."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time


def benchmark_key(hardware, version, digest, context, threads):
    inventory = asdict(hardware)
    inventory.pop("memory_available_mb", None)
    for gpu in inventory["gpus"]:
        gpu.pop("memory_available_mb", None)
    data = [inventory, version, digest, context, threads]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def backend_preference(report, key):
    if not isinstance(report, dict) or report.get("kind") != "rag_hardware_benchmark" or report.get("schema") != 1:
        return None
    timings = {"cpu": [], "gpu-offload": []}
    for run in report.get("runs", []):
        value = run.get("wall_seconds")
        if (run.get("key") == key and run.get("status") == "completed"
                and run.get("actual_backend") in timings
                and type(value) in (float, int) and math.isfinite(value) and value > 0):
            timings[run["actual_backend"]].append(value)
    if min(map(len, timings.values())) < 2:
        return None
    cpu, gpu = (statistics.median(timings[backend]) for backend in ("cpu", "gpu-offload"))
    # Short synthetic calibration only; below a 10% difference prefer conservative CPU.
    return "gpu-auto" if gpu < cpu * .9 else "cpu"


def read_preference(path, key):
    try:
        return backend_preference(json.loads(Path(path).read_text(encoding="utf-8")), key)
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(previous, dict) or previous.get("kind") != "rag_hardware_benchmark":
            raise ValueError("Не перезаписывается неизвестный пользовательский файл")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
            temporary = Path(file.name)
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def benchmark_model(model, session, hardware, context=4096, output_tokens=32, repeats=2):
    if not 2 <= repeats <= 5 or not 1 <= output_tokens <= 128 or not 512 <= context <= 16384:
        raise ValueError("Нужны repeats 2..5, output_tokens 1..128 и context 512..16384")
    import config
    from adaptive_runtime import execute, request_report
    version_response = session.get(config.OLLAMA_URL + "/api/version", timeout=5)
    version_response.raise_for_status()
    version = version_response.json().get("version")
    if not isinstance(version, str) or not version:
        raise RuntimeError("Ollama не сообщила версию; калибровка не привязывается к неизвестному runtime")
    payload = {"model": model, "stream": False, "think": False, "keep_alive": "5m",
               "messages": [{"role": "user", "content": "Продолжи счёт целыми числами: один, два, три, четыре, пять."}],
               "options": {"temperature": 0, "seed": 42, "num_ctx": context, "num_predict": output_tokens}}
    report = {"schema": 1, "kind": "rag_hardware_benchmark", "model": model,
              "hardware": hardware.to_dict(), "ollama_version": version, "runs": [],
              "limitations": ["Короткий синтетический запрос, не оценка качества RAG",
                              "Измеренная latency не гарантирует выигрыш на других запросах",
                              "Пиковое потребление памяти не измеряется"]}
    for backend in ("cpu", "gpu"):
        for repeat in range(repeats):
            started = time.perf_counter()
            try:
                response = execute(payload, session, hardware=hardware, fixed_model=True, force_backend=backend)
                if response.status_code != 200:
                    raise RuntimeError(f"Ollama {response.status_code}: {response.text[:200]}")
                runtime = request_report()
                plan = runtime["plan"]
                data = response.json()

                def rate(count_key, duration_key):
                    count, duration = data.get(count_key), data.get(duration_key)
                    if (type(count) in (int, float) and type(duration) in (int, float)
                            and math.isfinite(count) and math.isfinite(duration) and duration > 0 and count > 0):
                        return round(count * 1e9 / duration, 3)
                    return None

                run = {"status": "completed", "requested_backend": backend, "repeat": repeat,
                       "actual_backend": runtime["actual_backend"],
                       "wall_seconds": round(time.perf_counter() - started, 6),
                       "key": benchmark_key(hardware, version, plan["digest"], plan["num_ctx"], plan["num_thread"]),
                       "plan": plan, "output_tokens_per_second": rate("eval_count", "eval_duration"),
                       "input_tokens_per_second": rate("prompt_eval_count", "prompt_eval_duration"),
                       "load_duration_ns": data.get("load_duration"),
                       "memory_snapshot": runtime.get("memory_snapshot"), "warnings": runtime["warnings"]}
            except Exception as error:
                run = {"status": "failed", "requested_backend": backend, "repeat": repeat, "error": str(error)}
            report["runs"].append(run)
    return report


def main(argv=None):
    import config
    from hardware_detector import detect_hardware
    from local_transport import local_session
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, default=config.HARDWARE_BENCHMARK_FILE)
    args = parser.parse_args(argv)
    try:
        with local_session() as session:
            report = benchmark_model(args.model, session, detect_hardware(), args.context, args.output_tokens, args.repeats)
        write_report(report, args.output)
        print(json.dumps({"report": str(args.output), "completed": sum(run["status"] == "completed" for run in report["runs"])}, ensure_ascii=False))
        return 0 if all(run["status"] == "completed" for run in report["runs"]) else 1
    except Exception as error:
        print(json.dumps({"error": str(error), "measured": False}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
