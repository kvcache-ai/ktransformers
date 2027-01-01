import importlib.util
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "python" / "cli" / "utils" / "user_model_registry.py"
SPEC = importlib.util.spec_from_file_location("user_model_registry_under_test", REGISTRY_PATH)
assert SPEC is not None and SPEC.loader is not None
user_model_registry = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = user_model_registry
SPEC.loader.exec_module(user_model_registry)


class TestUserModelRegistryMigration(unittest.TestCase):
    def test_load_persists_generated_uuids_for_legacy_entries(self):
        with TemporaryDirectory() as tmp:
            registry_file = Path(tmp) / "user_models.yaml"
            legacy_payload = {
                "version": "1.0",
                "models": [
                    {
                        "name": "legacy-model",
                        "path": str(Path(tmp) / "legacy-model"),
                        "format": "safetensors",
                    }
                ],
            }
            registry_file.write_text(yaml.safe_dump(legacy_payload, sort_keys=False), encoding="utf-8")

            first_load = user_model_registry.UserModelRegistry(registry_file)
            generated_id = first_load.get_model("legacy-model").id
            self.assertIsNotNone(generated_id)
            self.assertTrue(len(generated_id) > 0)

            persisted = yaml.safe_load(registry_file.read_text(encoding="utf-8"))
            self.assertEqual(persisted["models"][0]["id"], generated_id)

            second_load = user_model_registry.UserModelRegistry(registry_file)
            self.assertEqual(second_load.get_model("legacy-model").id, generated_id)

    def test_load_preserves_existing_uuids(self):
        with TemporaryDirectory() as tmp:
            registry_file = Path(tmp) / "user_models.yaml"
            existing_id = "11111111-2222-3333-4444-555555555555"
            payload = {
                "version": "1.0",
                "models": [
                    {
                        "id": existing_id,
                        "name": "modern-model",
                        "path": str(Path(tmp) / "modern-model"),
                        "format": "gguf",
                    }
                ],
            }
            registry_file.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

            loaded = user_model_registry.UserModelRegistry(registry_file)
            self.assertEqual(loaded.get_model("modern-model").id, existing_id)


if __name__ == "__main__":
    unittest.main()
