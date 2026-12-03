import unittest

from hardware_detector import GPUInfo
from hardware_profiles import resolve_profile
from runtime_policy import choose_plan, estimate_memory_mb
from test_hardware import inventory


def model(name, size_mb, parameters):
    return {"name": name, "size": size_mb * 1024 * 1024,
            "digest": "digest-" + name, "details": {"parameter_size": parameters}}


MODELS = [model("qwen3:1.7b", 1200, "1.7B"), model("qwen3:4b", 2500, "4B"),
          model("qwen3:8b", 5000, "8B")]


class RuntimePolicyTests(unittest.TestCase):
    def plan(self, hardware=None, **kwargs):
        hardware = hardware or inventory()
        return choose_plan(hardware, resolve_profile("AUTO", hardware), MODELS,
                           "qwen3:8b", [entry["name"] for entry in MODELS],
                           {"num_ctx": 4096, "num_predict": 900}, **kwargs)

    def test_lite_balanced_and_gpu_choose_only_installed_candidates(self):
        self.assertEqual(self.plan(inventory(ram=6 * 1024)).model, "qwen3:1.7b")
        self.assertEqual(self.plan().model, "qwen3:4b")
        gpu = inventory(gpus=[GPUInfo("nvidia", memory_total_mb=8192)])
        self.assertEqual(self.plan(gpu).model, "qwen3:8b")
        self.assertEqual(self.plan(gpu).backend, "gpu-auto")

    def test_fixed_does_not_substitute_even_when_another_model_fits(self):
        with self.assertRaises(RuntimeError):
            self.plan(inventory(ram=6 * 1024), policy="FIXED")
        self.assertEqual(self.plan(policy="FIXED").model, "qwen3:8b")

    def test_physical_cores_bound_threads_and_cpu_fallback_is_explicit(self):
        gpu = inventory(gpus=[GPUInfo("nvidia", memory_total_mb=8192)])
        plan = self.plan(gpu, cpu_only=True)
        self.assertEqual(plan.backend, "cpu")
        self.assertLessEqual(plan.num_thread, gpu.physical_cores)

    def test_insufficient_or_unknown_available_memory_is_not_assumed_safe(self):
        from dataclasses import replace
        for hw in [inventory(ram=2048), replace(inventory(), memory_available_mb=None)]:
            with self.subTest(hw=hw), self.assertRaises(RuntimeError):
                self.plan(hw)

    def test_unknown_model_size_is_not_assumed_to_fit(self):
        hw = inventory()
        with self.assertRaises(RuntimeError):
            choose_plan(hw, resolve_profile("AUTO", hw), [{"name": "custom"}], "custom", [],
                        {"num_ctx": 2048}, policy="FIXED")

    def test_only_selected_resident_model_receives_memory_credit(self):
        hw = inventory(ram=7000)
        residents = [{"digest": MODELS[-1]["digest"], "size": 5000 * 1024 * 1024, "size_vram": 0}]
        self.assertEqual(self.plan(hw, residents=residents, policy="FIXED").model, "qwen3:8b")
        residents[0]["digest"] = "other"
        with self.assertRaises(RuntimeError):
            self.plan(hw, residents=residents, policy="FIXED")

    def test_memory_estimate_grows_with_context(self):
        self.assertGreater(estimate_memory_mb(MODELS[-1], 8192), estimate_memory_mb(MODELS[-1], 2048))

    def test_auto_does_not_increase_model_above_configured_baseline(self):
        hw = inventory(gpus=[GPUInfo("nvidia", memory_total_mb=8192)])
        plan = choose_plan(hw, resolve_profile("AUTO", hw), MODELS, "qwen3:1.7b",
                           [entry["name"] for entry in MODELS], {"num_ctx": 4096})
        self.assertEqual(plan.model, "qwen3:1.7b")

    def test_auto_does_not_replace_quantized_baseline_with_larger_weight_file(self):
        hw = inventory()
        entries = [MODELS[-1], model("qwen3:4b", 8000, "4B")]
        plan = choose_plan(hw, resolve_profile("AUTO", hw), entries, "qwen3:8b",
                           ["qwen3:4b"], {"num_ctx": 4096})
        self.assertEqual(plan.model, "qwen3:8b")

    def test_memory_pressure_does_not_silently_reduce_requested_context(self):
        plan = self.plan(inventory(ram=6 * 1024))
        self.assertEqual(plan.profile, "CPU_LITE")
        self.assertEqual(plan.num_ctx, 4096)

    def test_cpu_oom_can_exclude_large_model_without_selecting_unknown_models(self):
        result = self.plan(excluded=["qwen3:4b"], max_model_size=MODELS[1]["size"])
        self.assertEqual(result.model, "qwen3:1.7b")


if __name__ == "__main__":
    unittest.main()
