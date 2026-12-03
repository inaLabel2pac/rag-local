from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hardware_detector import _nvidia_gpu, _windows_gpus


class HardwareProbeTests(unittest.TestCase):
    def test_nvidia_probe_reports_free_memory_and_driver_without_inventing_shared_ram(self):
        result = SimpleNamespace(returncode=0, stdout="NVIDIA RTX, 8192, 6100, 555.42\n")
        with patch("hardware_detector.shutil.which", return_value="nvidia-smi"), \
             patch("hardware_detector.subprocess.run", return_value=result):
            gpu = _nvidia_gpu()
        self.assertEqual(gpu.memory_total_mb, 8192)
        self.assertEqual(gpu.memory_available_mb, 6100)
        self.assertEqual(gpu.driver_version, "555.42")

    def test_failed_driver_probe_is_not_a_usable_accelerator(self):
        with patch("hardware_detector.shutil.which", return_value="nvidia-smi"), \
             patch("hardware_detector.subprocess.run", return_value=SimpleNamespace(returncode=1)):
            self.assertIsNone(_nvidia_gpu())

    def test_windows_probe_preserves_unknown_dedicated_memory(self):
        result = SimpleNamespace(returncode=0, stdout='[{"Name":"Intel Iris Xe","DriverVersion":"test"}]')
        with patch("hardware_detector.shutil.which", return_value="powershell"), \
             patch("hardware_detector.subprocess.run", return_value=result):
            gpu = _windows_gpus()[0]
        self.assertEqual(gpu.vendor, "intel")
        self.assertEqual(gpu.kind, "integrated")
        self.assertIsNone(gpu.memory_total_mb)


if __name__ == "__main__":
    unittest.main()
