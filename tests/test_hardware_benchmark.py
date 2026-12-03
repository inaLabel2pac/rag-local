from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import adaptive_runtime
from hardware_benchmark import backend_preference, benchmark_key, benchmark_model, read_preference, write_report
from hardware_detector import GPUInfo
from test_adaptive_runtime import Response, Session
from test_hardware import inventory


class HardwareBenchmarkTests(unittest.TestCase):
    def test_fingerprint_ignores_free_memory_but_not_model_runtime_or_driver(self):
        hw = inventory(gpus=[GPUInfo("nvidia", memory_total_mb=8192, memory_available_mb=7000, driver_version="1")])
        key = benchmark_key(hw, "v1", "digest", 4096, 6)
        changed_free = replace(hw, memory_available_mb=5000,
                               gpus=(replace(hw.gpus[0], memory_available_mb=6000),))
        self.assertEqual(key, benchmark_key(changed_free, "v1", "digest", 4096, 6))
        for version, digest, context, threads in [("v2", "digest", 4096, 6), ("v1", "new", 4096, 6),
                                                  ("v1", "digest", 8192, 6), ("v1", "digest", 4096, 4)]:
            self.assertNotEqual(key, benchmark_key(hw, version, digest, context, threads))
        self.assertNotEqual(key, benchmark_key(replace(hw, gpus=(replace(hw.gpus[0], driver_version="2"),)),
                                                "v1", "digest", 4096, 6))

    def test_preference_requires_two_confirmed_runs_for_both_backends(self):
        report = {"kind": "rag_hardware_benchmark", "schema": 1, "runs": []}
        for backend, seconds in [("cpu", 2), ("gpu-offload", 1)]:
            report["runs"].append({"key": "k", "status": "completed", "actual_backend": backend, "wall_seconds": seconds})
        self.assertIsNone(backend_preference(report, "k"))
        report["runs"] *= 2
        self.assertEqual(backend_preference(report, "k"), "gpu-auto")
        self.assertIsNone(backend_preference(report, "other"))
        for run in report["runs"]:
            run["actual_backend"] = "unconfirmed"
        self.assertIsNone(backend_preference(report, "k"))

    def test_report_round_trip_and_unknown_user_file_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text('{"user": "data"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                write_report({"kind": "rag_hardware_benchmark"}, path)
            self.assertIn("user", path.read_text())
            target = Path(directory) / "new-report.json"
            write_report({"kind": "rag_hardware_benchmark", "schema": 1, "runs": []}, target)
            self.assertIsNone(read_preference(target, "unknown"))

    def test_cli_benchmark_records_only_reported_metrics(self):
        hardware = inventory(gpus=[GPUInfo("nvidia", memory_total_mb=8192)])
        session = Session()
        original_get = session.get
        session.get = lambda url, timeout: (Response({"version": "test"}) if url.endswith("/version")
                                            else original_get(url, timeout))
        with patch.object(adaptive_runtime, "_OWNED", {}), patch.object(adaptive_runtime, "_CPU_ONLY", set()):
            report = benchmark_model("qwen3:8b", session, hardware)
        self.assertEqual(len(report["runs"]), 4)
        self.assertTrue(all(run["status"] == "completed" for run in report["runs"]))
        self.assertTrue(all(run["output_tokens_per_second"] is None for run in report["runs"]))
        self.assertEqual({run["actual_backend"] for run in report["runs"]}, {"cpu", "gpu-offload"})
        adaptive_runtime.reset_request_report()


if __name__ == "__main__":
    unittest.main()
