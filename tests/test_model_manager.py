import unittest
from unittest.mock import patch

import config
from model_manager import list_local_models, model_is_installed, warm_local_model


class Response:
    def __init__(self, data=None):
        self.data = data or {}
        self.status_code = 200

    def json(self):
        return self.data

    def raise_for_status(self):
        return None


class FakeSession:
    def __init__(self, models=None):
        self.models = models or []
        self.calls = []

    def get(self, url, timeout):
        self.calls.append(("get", url))
        return Response({"models": self.models})

    def post(self, url, json, timeout):
        self.calls.append(("post", url, json))
        if url.endswith("/show"):
            return Response({"capabilities": ["completion"]})
        return Response({"done": True})


class ModelManagerTests(unittest.TestCase):
    def test_lists_only_models_reported_by_local_ollama(self):
        session = FakeSession([{"name": "qwen3:8b"}])
        with patch.object(config, "OLLAMA_URL", "http://127.0.0.1:11434"):
            models = list_local_models(session)
        self.assertEqual(models, [{"name": "qwen3:8b"}])
        self.assertEqual(session.calls[0][0], "get")

    def test_missing_model_is_not_pulled_or_warmed(self):
        session = FakeSession([])
        with patch.object(config, "OLLAMA_URL", "http://127.0.0.1:11434"):
            result = warm_local_model("qwen3:8b", session=session)
        self.assertFalse(result["warmed"])
        self.assertEqual([call[0] for call in session.calls], ["get"])

    def test_warms_installed_model_with_one_token_and_no_proxy(self):
        session = FakeSession([{"name": "qwen3:8b", "size": 3000 * 1024 * 1024}])
        with patch.object(config, "OLLAMA_URL", "http://127.0.0.1:11434"), \
             patch("model_manager.config.get_runtime_profile") as profile:
            profile.return_value.context_tokens = 2048
            profile.return_value.generation_tokens = 1600
            profile.return_value.name = "CPU_LITE"
            profile.return_value.cpu_threads = 4
            result = warm_local_model("qwen3:8b", session=session)
        self.assertTrue(result["warmed"])
        payload = next(call[2] for call in session.calls if call[0] == "post" and call[1].endswith("/api/generate"))
        self.assertEqual(payload["options"]["num_predict"], 1)
        self.assertEqual(payload["options"]["num_gpu"], 0)
        self.assertEqual(payload["options"]["num_thread"], 4)

    def test_remote_endpoint_rejected(self):
        with patch.object(config, "OLLAMA_URL", "https://example.invalid"):
            with self.assertRaises(RuntimeError):
                list_local_models(FakeSession())

    def test_installed_tag_matching(self):
        self.assertTrue(model_is_installed("qwen3", [{"name": "qwen3:latest"}]))
        self.assertFalse(model_is_installed("qwen3:8b", [{"name": "qwen3:4b"}]))


if __name__ == "__main__":
    unittest.main()
