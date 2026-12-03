import copy
import unittest
from unittest.mock import patch

import requests
import adaptive_runtime
import config
from hardware_detector import GPUInfo
from test_hardware import inventory
from test_runtime_policy import MODELS


class Response:
    def __init__(self, data=None, status=200, text=""):
        self.data, self.status_code, self.text = data or {}, status, text

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(self.text)


class Session:
    def __init__(self, responses=()):
        self.models = copy.deepcopy(MODELS)
        self.loaded = []
        self.responses = list(responses)
        self.inferences, self.unloads = [], []
        self.capabilities = ["completion"]

    def get(self, url, timeout):
        return Response({"models": self.models if url.endswith("/tags") else self.loaded})

    def post(self, url, json, timeout):
        if url.endswith("/show"):
            return Response({"capabilities": self.capabilities,
                             "model_info": {"qwen3.context_length": 32768, "qwen3.block_count": 32}})
        if url.endswith("/generate") and json.get("keep_alive") == 0 and not json.get("prompt"):
            self.unloads.append(json["model"])
            self.loaded = [entry for entry in self.loaded if entry["name"] != json["model"]]
            return Response()
        self.inferences.append(copy.deepcopy(json))
        response = self.responses.pop(0) if self.responses else Response({"message": {"content": '{"ok": true}'}})
        if isinstance(response, Exception):
            raise response
        if response.status_code == 200:
            entry = next(entry for entry in self.models if entry["name"] == json["model"])
            self.loaded = [value for value in self.loaded if value["name"] != entry["name"]]
            self.loaded.append({**entry, "size_vram": 0 if json["options"]["num_gpu"] == 0 else entry["size"]})
        return response


class AdaptiveRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.patches = [patch.object(config, "HARDWARE_ADAPTATION", True),
                        patch.object(config, "HARDWARE_PROFILE", "AUTO"),
                        patch.object(config, "LLM_MODEL_POLICY", "AUTO"),
                        patch.object(config, "HARDWARE_MEMORY_GUARD", True),
                        patch.object(adaptive_runtime, "_OWNED", {}),
                        patch.object(adaptive_runtime, "_CPU_ONLY", set()),
                        patch.object(adaptive_runtime, "_LATEST", {})]
        for item in self.patches:
            item.start()
        adaptive_runtime.reset_request_report()
        self.payload = {"model": "qwen3:8b", "messages": [{"role": "user", "content": "Доказательства"}],
                        "stream": False, "options": {"num_ctx": 4096, "num_predict": 900}}
        self.gpu = inventory(gpus=[GPUInfo("nvidia", memory_total_mb=8192)])

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        adaptive_runtime.reset_request_report()

    def test_auto_selection_reaches_actual_payload_and_report(self):
        session = Session()
        adaptive_runtime.execute(self.payload, session, hardware=inventory())
        self.assertEqual(session.inferences[0]["model"], "qwen3:4b")
        self.assertEqual(session.inferences[0]["options"]["num_gpu"], 0)
        self.assertEqual(adaptive_runtime.request_report()["actual_backend"], "cpu")
        self.assertEqual(self.payload["model"], "qwen3:8b")

    def test_gpu_error_retries_on_cpu_and_sticks_to_cpu_afterwards(self):
        session = Session([Response(status=500, text="CUDA out of memory"), Response()])
        adaptive_runtime.execute(self.payload, session, hardware=self.gpu)
        self.assertEqual([value["options"]["num_gpu"] for value in session.inferences], [-1, 0])
        self.assertEqual([value["model"] for value in session.inferences], ["qwen3:8b", "qwen3:8b"])
        self.assertIn("qwen3:8b", session.unloads)
        self.assertEqual(adaptive_runtime.request_report()["actual_backend"], "cpu")
        adaptive_runtime.execute(self.payload, session, hardware=self.gpu)
        self.assertEqual(session.inferences[-1]["options"]["num_gpu"], 0)

    def test_cpu_oom_selects_only_smaller_model_without_truncating_messages(self):
        session = Session([Response(status=500, text="unable to allocate memory"), Response()])
        adaptive_runtime.execute(self.payload, session, hardware=inventory())
        self.assertEqual([value["model"] for value in session.inferences], ["qwen3:4b", "qwen3:1.7b"])
        self.assertTrue(all(value["messages"] == self.payload["messages"] for value in session.inferences))
        self.assertTrue(all(value["options"]["num_ctx"] == 4096 for value in session.inferences))

    def test_fixed_policy_does_not_replace_model_on_oom(self):
        session = Session([Response(status=500, text="out of memory")])
        with patch.object(config, "LLM_MODEL_POLICY", "FIXED"):
            response = adaptive_runtime.execute(self.payload, session, hardware=inventory())
        self.assertEqual(response.status_code, 500)
        self.assertEqual(len(session.inferences), 1)

    def test_network_timeout_and_non_gpu_errors_are_not_replayed(self):
        for error in [requests.Timeout("timeout"), Response(status=500, text="invalid schema")]:
            session = Session([error])
            if isinstance(error, Exception):
                with self.assertRaises(requests.Timeout):
                    adaptive_runtime.execute(self.payload, session, hardware=self.gpu)
            else:
                self.assertEqual(adaptive_runtime.execute(self.payload, session, hardware=self.gpu).status_code, 500)
            self.assertEqual(len(session.inferences), 1)

    def test_memory_guard_blocks_before_model_is_loaded(self):
        session = Session()
        with self.assertRaises(RuntimeError):
            adaptive_runtime.execute(self.payload, session, hardware=inventory(ram=2048))
        self.assertEqual(session.inferences, [])
        self.assertEqual(adaptive_runtime.request_report()["state"], "blocked_or_failed")

    def test_low_vram_caps_layers_or_chooses_cpu_before_allocation(self):
        for free in (1024, 100):
            session = Session()
            hardware = inventory(gpus=[GPUInfo("nvidia", memory_total_mb=8192, memory_available_mb=free)])
            adaptive_runtime.execute(self.payload, session, hardware=hardware)
            layers = session.inferences[0]["options"]["num_gpu"]
            self.assertGreaterEqual(layers, 0)
            self.assertLessEqual(layers, 2)
            if free == 100:
                self.assertEqual(layers, 0)

    def test_status_is_accessible_while_generation_lock_is_held(self):
        import threading
        finished = threading.Event()
        with adaptive_runtime._LOCK:
            thread = threading.Thread(target=lambda: (adaptive_runtime.runtime_status(), finished.set()), daemon=True)
            thread.start()
            self.assertTrue(finished.wait(2))
        thread.join(timeout=2)

    def test_matching_measurement_can_prefer_cpu_without_gpu_attempt(self):
        import tempfile
        from pathlib import Path
        from hardware_benchmark import benchmark_key, write_report
        session = Session()
        original_get = session.get
        session.get = lambda url, timeout: (Response({"version": "test-version"})
                                            if url.endswith("/version") else original_get(url, timeout))
        key = benchmark_key(self.gpu, "test-version", MODELS[-1]["digest"], 4096, 6)
        runs = [{"status": "completed", "key": key, "actual_backend": backend, "wall_seconds": seconds}
                for backend, seconds in [("cpu", 1), ("cpu", 1), ("gpu-offload", 2), ("gpu-offload", 2)]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.json"
            write_report({"kind": "rag_hardware_benchmark", "schema": 1, "runs": runs}, path)
            with patch.object(config, "HARDWARE_BENCHMARK_FILE", path):
                adaptive_runtime.execute(self.payload, session, hardware=self.gpu)
        self.assertEqual(session.inferences[0]["options"]["num_gpu"], 0)

    def test_switch_unloads_only_models_previously_used_by_application(self):
        session = Session()
        session.loaded = [{"name": "external:latest", "digest": "external", "size": 1, "size_vram": 0}]
        adaptive_runtime.execute(self.payload, session, hardware=inventory())
        smaller = {**self.payload, "model": "qwen3:1.7b"}
        adaptive_runtime.execute(smaller, session, hardware=inventory(), fixed_model=True)
        self.assertEqual(session.unloads, ["qwen3:4b"])
        self.assertTrue(any(value["name"] == "external:latest" for value in session.loaded))

    def test_embedding_only_model_is_never_used_for_generation(self):
        session = Session()
        session.capabilities = ["embedding"]
        with self.assertRaises(RuntimeError):
            adaptive_runtime.execute(self.payload, session, hardware=inventory())
        self.assertEqual(session.inferences, [])

    def test_bounded_recovery_has_at_most_three_inference_calls(self):
        session = Session([Response(status=500, text="CUDA out of memory"),
                           Response(status=500, text="out of memory"), Response(status=500, text="out of memory")])
        response = adaptive_runtime.execute(self.payload, session, hardware=self.gpu)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(len(session.inferences), 3)

    def test_chat_json_really_uses_adaptive_execution(self):
        from rag import _chat_json
        session = Session()
        with patch("rag._session", return_value=session), \
             patch.object(config, "get_hardware_info", return_value=inventory()), \
             patch("adaptive_runtime._memory", return_value=(16384, 16384)):
            self.assertEqual(_chat_json([{"role": "user", "content": "Запрос"}], {"type": "object"}), {"ok": True})
        self.assertEqual(session.inferences[0]["model"], "qwen3:4b")


if __name__ == "__main__":
    unittest.main()
