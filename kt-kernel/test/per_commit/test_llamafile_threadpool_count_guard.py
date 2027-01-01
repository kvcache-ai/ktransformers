import importlib.util
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"


def _load_llamafile_module():
    try:
        import torch  # noqa: F401
    except Exception:
        torch = SimpleNamespace(Tensor=object)

    pkg_name = "kt_llamafile_tp_guard_test_pkg"
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_ROOT)]
    utils_pkg = ModuleType(f"{pkg_name}.utils")
    utils_pkg.__path__ = [str(PYTHON_ROOT / "utils")]

    class _FakeBaseMoEWrapper:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    experts_base_stub = ModuleType(f"{pkg_name}.experts_base")
    experts_base_stub.BaseMoEWrapper = _FakeBaseMoEWrapper

    loader_stub = ModuleType(f"{pkg_name}.utils.loader")
    loader_stub.GGUFLoader = lambda path: SimpleNamespace(path=path)

    ext_pkg = ModuleType("kt_kernel_ext")
    ext_pkg.__path__ = []
    ext_moe = ModuleType("kt_kernel_ext.moe")
    ext_moe.MOEConfig = object
    ext_moe.MOE = object
    ext_kv = ModuleType("kt_kernel_ext.kvcache")
    ext_kv.ggml_type = object
    ext_pkg.moe = ext_moe
    ext_pkg.kvcache = ext_kv

    modules = {
        "torch": sys.modules.get("torch", torch),
        pkg_name: pkg,
        utils_pkg.__name__: utils_pkg,
        experts_base_stub.__name__: experts_base_stub,
        loader_stub.__name__: loader_stub,
        "kt_kernel_ext": ext_pkg,
        "kt_kernel_ext.moe": ext_moe,
        "kt_kernel_ext.kvcache": ext_kv,
    }
    return pkg_name, modules


def _make_wrapper(llamafile_mod, weight_path: str, *, threadpool_count: int, moe_intermediate_size: int = 512):
    return llamafile_mod.LlamafileMoEWrapper(
        layer_idx=0,
        num_experts=4,
        num_experts_per_tok=2,
        hidden_size=256,
        moe_intermediate_size=moe_intermediate_size,
        gpu_experts_mask=None,
        cpuinfer_threads=4,
        threadpool_count=threadpool_count,
        weight_path=weight_path,
        chunked_prefill_size=32,
    )


class TestLlamafileThreadpoolCountGuard(unittest.TestCase):
    def test_valid_positive_threadpool_count_splits_blocks(self):
        pkg_name, modules = _load_llamafile_module()
        with patch.dict(sys.modules, modules), TemporaryDirectory() as tmp:
            spec = importlib.util.spec_from_file_location(
                f"{pkg_name}.utils.llamafile", PYTHON_ROOT / "utils" / "llamafile.py"
            )
            assert spec is not None and spec.loader is not None
            llamafile_mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = llamafile_mod
            spec.loader.exec_module(llamafile_mod)

            wrapper = _make_wrapper(llamafile_mod, tmp, threadpool_count=2, moe_intermediate_size=512)
            self.assertEqual(wrapper.threadpool_count, 2)
            self.assertEqual(wrapper.moe_intermediate_size, 512)

            for bad_tp in (0, -1, -2, False):
                with self.subTest(threadpool_count=bad_tp):
                    with self.assertRaisesRegex(ValueError, "threadpool_count must be a positive integer"):
                        _make_wrapper(llamafile_mod, tmp, threadpool_count=bad_tp, moe_intermediate_size=512)


if __name__ == "__main__":
    unittest.main()
