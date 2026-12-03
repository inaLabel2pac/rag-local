import unittest
from unittest.mock import patch

from backend_manager import select_available_backend
import config
from hardware_detector import GPUInfo, HardwareInfo
from hardware_profiles import resolve_profile
from local_benchmark import benchmark_search


def inventory(ram=16 * 1024, gpus=(), backends=(), system="Linux", machine="x86_64"):
    return HardwareInfo(system, machine, "test cpu", 12, 6, ("avx2",), ram, ram,
                        tuple(gpus), tuple(backends))


class HardwareProfileTests(unittest.TestCase):
    def test_auto_uses_balanced_cpu_when_accelerator_is_not_confirmed(self):
        profile = resolve_profile("AUTO", inventory(gpus=(GPUInfo("intel", kind="integrated"),)))
        self.assertEqual(profile.name, "CPU_BALANCED")
        self.assertLessEqual(profile.max_parallel_models, 1)

    def test_lite_profile_limits_context_and_generation(self):
        profile = resolve_profile("CPU_LITE", inventory(ram=8 * 1024))
        self.assertEqual((profile.context_tokens, profile.generation_tokens), (2048, 1600))
        self.assertLessEqual(profile.cpu_threads, 4)

    def test_gpu_auto_requires_confirmed_inventory(self):
        hw = inventory(gpus=(GPUInfo("nvidia", "test", 8192, "discrete", "nvidia-smi"),))
        self.assertEqual(resolve_profile("AUTO", hw).name, "NVIDIA_GPU")

    def test_unknown_profile_rejected(self):
        with self.assertRaises(ValueError):
            resolve_profile("NOT_A_PROFILE", inventory())

    def test_backend_falls_back_to_cpu_without_hiding_selection(self):
        self.assertEqual(select_available_backend("cuda", {"cpu"}), "cpu")
        self.assertEqual(select_available_backend("ollama", {"ollama", "cpu"}), "ollama")
        with self.assertRaises(RuntimeError):
            select_available_backend("cuda", set())

    def test_benchmark_reports_only_local_search_metrics(self):
        class FakeSearcher:
            mode = "bm25"
            chunks = [{"text": "test"}]

            def search(self, query, k):
                return [query][:k]

        result = benchmark_search(FakeSearcher(), ["test"], repeats=2)
        self.assertEqual(result["search_mode"], "bm25")
        self.assertEqual(result["queries"], 1)
        self.assertIn("search_ms_p95", result)
        self.assertNotIn("tokens_per_second", result)

    def test_cpu_lite_profile_bounds_real_ollama_options(self):
        profile = resolve_profile("CPU_LITE", inventory(ram=8 * 1024))
        with patch.object(config, "get_runtime_profile", return_value=profile):
            options = config.llm_options(num_ctx=8192, num_predict=3000, temperature=0)
        self.assertEqual(options["num_ctx"], 2048)
        self.assertEqual(options["num_predict"], 1600)
        self.assertEqual(options["num_gpu"], 0)
        self.assertEqual(options["num_thread"], 4)

    def test_balanced_profile_does_not_exceed_selected_limits(self):
        profile = resolve_profile("CPU_BALANCED", inventory())
        with patch.object(config, "get_runtime_profile", return_value=profile):
            options = config.llm_options(num_ctx=8192, num_predict=3000)
        self.assertEqual(options["num_ctx"], 4096)
        self.assertEqual(options["num_predict"], 3000)


if __name__ == "__main__":
    unittest.main()
