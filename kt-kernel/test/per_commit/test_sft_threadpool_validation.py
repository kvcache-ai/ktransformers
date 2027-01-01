import ast
import copy
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
SFT_ROOT = PYTHON_ROOT / "sft"
EXPERTS_BASE_PATH = PYTHON_ROOT / "experts_base.py"


def _load_sft_config():
    pkg_name = "kt_sft_threadpool_validation_test_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_ROOT)]
    sft_pkg = types.ModuleType(f"{pkg_name}.sft")
    sft_pkg.__path__ = [str(SFT_ROOT)]
    sys.modules[pkg_name] = pkg
    sys.modules[sft_pkg.__name__] = sft_pkg

    for sub in ("backend", "config"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.sft.{sub}", SFT_ROOT / f"{sub}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[f"{pkg_name}.sft.config"]


def _compile_moe_base_with_fake_ext():
    calls = []

    class FakeWorkerPoolConfig:
        def __init__(self):
            self.subpool_count = 0
            self.subpool_numa_map = []
            self.subpool_thread_count = []

    def fake_cpu_infer(worker_config):
        calls.append(
            (
                list(worker_config.subpool_numa_map),
                list(worker_config.subpool_thread_count),
                int(worker_config.subpool_count),
            )
        )
        return ("CPUInfer", calls[-1])

    tree = ast.parse(EXPERTS_BASE_PATH.read_text(encoding="utf-8"))
    moe_base_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_MoEBase")
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                copy.deepcopy(moe_base_cls),
            ],
            type_ignores=[],
        )
    )
    namespace = {
        "torch": types.SimpleNamespace(),
        "kt_kernel_ext": types.SimpleNamespace(
            WorkerPoolConfig=FakeWorkerPoolConfig,
            CPUInfer=fake_cpu_infer,
        ),
        "_ensure_ascend_callback_worker": lambda: None,
    }
    exec(compile(module, str(EXPERTS_BASE_PATH), "exec"), namespace)
    return namespace["_MoEBase"], calls


sft_config = _load_sft_config()
KTConfig = sft_config.KTConfig


class TestSftThreadpoolValidation(unittest.TestCase):
    def _clean_env(self) -> dict[str, str]:
        return {k: v for k, v in os.environ.items() if not k.startswith("ACCELERATE_KT_") and not k.startswith("KT_")}

    def test_kt_config_accepts_valid_and_rejects_zero_or_insufficient_threads(self):
        with patch.dict(os.environ, self._clean_env(), clear=True):
            control = KTConfig(kt_num_threads=4, kt_tp_enabled=True, kt_threadpool_count=2)
            self.assertEqual(control.kt_num_threads, 4)
            self.assertEqual(control.kt_threadpool_count, 2)

            # When TP is disabled, effective threadpool_count is 1.
            tp_off = KTConfig(kt_num_threads=1, kt_tp_enabled=False, kt_threadpool_count=4)
            self.assertEqual(tp_off.kt_num_threads, 1)

            # When kt_num_threads is omitted under TP, it defaults to effective_tp_count.
            inferred = KTConfig(kt_tp_enabled=True, kt_threadpool_count=2)
            self.assertEqual(inferred.kt_num_threads, 2)

            for bad_kwargs in (
                {"kt_num_threads": 0, "kt_threadpool_count": 1},
                {"kt_num_threads": -2, "kt_threadpool_count": 1},
                {"kt_num_threads": 4, "kt_threadpool_count": 0},
                {"kt_num_threads": 4, "kt_threadpool_count": -1},
                {"kt_num_threads": 1, "kt_tp_enabled": True, "kt_threadpool_count": 4},
                {"kt_num_threads": 3, "kt_tp_enabled": True, "kt_threadpool_count": 4},
            ):
                with self.subTest(bad_kwargs=bad_kwargs):
                    with self.assertRaises(ValueError):
                        KTConfig(**bad_kwargs)

    def test_kt_config_rejects_invalid_env_thread_counts(self):
        for bad_env in (
            {"ACCELERATE_KT_NUM_THREADS": "0"},
            {"ACCELERATE_KT_THREADPOOL_COUNT": "0"},
            {
                "ACCELERATE_KT_TP_ENABLED": "true",
                "ACCELERATE_KT_NUM_THREADS": "1",
                "ACCELERATE_KT_THREADPOOL_COUNT": "4",
            },
        ):
            with self.subTest(bad_env=bad_env):
                with patch.dict(os.environ, {**self._clean_env(), **bad_env}, clear=True):
                    with self.assertRaises(ValueError):
                        KTConfig()

    def test_moe_base_get_cpu_infer_never_builds_zero_thread_subpools(self):
        moe_base, calls = _compile_moe_base_with_fake_ext()

        for threads, tp in ((0, 1), (-1, 1), (4, 0), (4, -1), (1, 4), (2, 3)):
            with self.subTest(threads=threads, tp=tp):
                with self.assertRaises(ValueError):
                    moe_base._get_cpu_infer(threads, tp)
        self.assertEqual(calls, [])

        moe_base._get_cpu_infer(4, 2)
        self.assertEqual(calls, [([0, 1], [2, 2], 2)])

        # Even after singleton initialization, invalid threadpool requests fail fast.
        with self.assertRaises(ValueError):
            moe_base._get_cpu_infer(1, 4)


if __name__ == "__main__":
    unittest.main()
