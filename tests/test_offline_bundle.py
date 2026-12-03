import tempfile
import unittest
from pathlib import Path

from check_offline import verify_bundle
from prepare_offline_manifest import build_manifest


class OfflineBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "wheelhouse").mkdir()
        (self.root / "wheelhouse" / "example.whl").write_bytes(b"fixture, not an installable wheel")
        (self.root / "requirements.lock").write_text("example==1", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_inventory_and_hash_verification(self):
        manifest = build_manifest(self.root)
        self.assertEqual(verify_bundle(self.root, manifest), [])
        (self.root / "requirements.lock").write_text("tampered", encoding="utf-8")
        self.assertTrue(verify_bundle(self.root, manifest))

    def test_unlisted_wheels_and_path_traversal_are_rejected(self):
        manifest = build_manifest(self.root)
        (self.root / "wheelhouse" / "unlisted.whl").write_bytes(b"unknown")
        self.assertTrue(verify_bundle(self.root, manifest))
        manifest["artifacts"].append({"path": "../outside", "size": 1, "sha256": "x"})
        self.assertTrue(any("путь" in error for error in verify_bundle(self.root, manifest)))

    def test_empty_manifest_is_not_reported_ready(self):
        self.assertTrue(verify_bundle(self.root, {"schema": 1, "artifacts": []}))


if __name__ == "__main__":
    unittest.main()
