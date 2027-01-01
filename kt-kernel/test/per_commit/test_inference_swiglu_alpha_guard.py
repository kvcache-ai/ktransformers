import ast
import copy
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

EXPERTS_PATH = Path(__file__).resolve().parents[2] / "python" / "experts.py"
ALLOWED_METHODS = ("FP8", "MXFP4", "MXFP8", "LLAMAFILE")
REJECTED_METHODS = (
    "AMXINT4",
    "AMXINT8",
    "RAWINT4",
    "BF16",
    "FP8_PERCHANNEL",
    "GPTQ_INT4",
    "SYCL_GPTQ_INT4",
    "NVFP4",
    "MOE_INT4",
    "MOE_INT8",
)


class _Recorder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _compile_factory():
    tree = ast.parse(EXPERTS_PATH.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_create_inference_wrapper"
    )
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                copy.deepcopy(function),
            ],
            type_ignores=[],
        )
    )
    namespace = {
        "AMXMoEWrapper": _Recorder,
        "NativeMoEWrapper": _Recorder,
        "LlamafileMoEWrapper": _Recorder,
        "GeneralMoEWrapper": _Recorder,
    }
    exec(compile(module, str(EXPERTS_PATH), "exec"), namespace)
    return namespace["_create_inference_wrapper"]


def _factory_kwargs(method: str, *, swiglu_alpha: float = 0.0, swiglu_limit: float = 0.0) -> dict:
    return {
        "layer_idx": 0,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "hidden_size": 128,
        "moe_intermediate_size": 128,
        "gpu_experts_mask": None,
        "cpuinfer_threads": 1,
        "threadpool_count": 1,
        "weight_path": "unused",
        "chunked_prefill_size": 1,
        "cpu_save": False,
        "max_deferred_experts_per_token": None,
        "method": method,
        "numa_nodes": None,
        "swiglu_limit": swiglu_limit,
        "swiglu_alpha": swiglu_alpha,
    }


class TestInferenceSwigluAlphaGuard(unittest.TestCase):
    def test_allowlisted_methods_forward_swiglu_alpha(self):
        factory = _compile_factory()
        for method in ALLOWED_METHODS:
            with self.subTest(method=method):
                wrapper = factory(**_factory_kwargs(method, swiglu_alpha=5.0))
                self.assertEqual(wrapper.kwargs["method"], method)
                self.assertEqual(wrapper.kwargs["swiglu_alpha"], 5.0)

    def test_non_allowlisted_methods_reject_nonzero_swiglu_alpha(self):
        factory = _compile_factory()
        for method in REJECTED_METHODS:
            with self.subTest(method=method):
                default_wrapper = factory(**_factory_kwargs(method, swiglu_alpha=0.0))
                self.assertEqual(default_wrapper.kwargs["method"], method)
                self.assertNotIn("swiglu_alpha", default_wrapper.kwargs)

                with self.assertRaisesRegex(ValueError, "swiglu_alpha=5.0 is only supported on"):
                    factory(**_factory_kwargs(method, swiglu_alpha=5.0))


if __name__ == "__main__":
    unittest.main()
