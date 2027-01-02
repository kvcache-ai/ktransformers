import ast
import copy
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="default")

EXPERTS_BASE_PATH = Path(__file__).resolve().parents[2] / "python" / "experts_base.py"


def _compile_moe_base_with_fake_ext():
    calls = []

    class FakeWorkerPoolConfig:
        def __init__(self):
            self.subpool_count = 0
            self.subpool_numa_map = []
            self.subpool_thread_count = []

    class FakeCPUInfer:
        def __init__(self, worker_config):
            self.spec = (
                list(worker_config.subpool_numa_map),
                list(worker_config.subpool_thread_count),
                int(worker_config.subpool_count),
            )
            calls.append(self.spec)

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
            CPUInfer=FakeCPUInfer,
        ),
        "_ensure_ascend_callback_worker": lambda: None,
    }
    exec(compile(module, str(EXPERTS_BASE_PATH), "exec"), namespace)
    return namespace["_MoEBase"], calls


class TestCPUInferSingletonConfig(unittest.TestCase):
    def test_reuses_matching_config_and_rebuilds_on_config_change(self):
        moe_base, calls = _compile_moe_base_with_fake_ext()

        # Control: first (4, 2, [0, 1]) builds ([0, 1], [2, 2], 2).
        first = moe_base._get_cpu_infer(4, 2, numa_nodes=[0, 1])
        self.assertEqual(calls, [([0, 1], [2, 2], 2)])
        self.assertEqual(first.spec, ([0, 1], [2, 2], 2))

        # Equivalent configuration (explicit [0, 1] or default sequential None) reuses singleton.
        same_explicit = moe_base._get_cpu_infer(4, 2, numa_nodes=[0, 1])
        same_default = moe_base._get_cpu_infer(4, 2, numa_nodes=None)
        self.assertIs(same_explicit, first)
        self.assertIs(same_default, first)
        self.assertEqual(len(calls), 1)

        # Trigger: second (12, 4, [0, 1, 2, 3]) rebuilds CPUInfer with new WorkerPoolConfig.
        second = moe_base._get_cpu_infer(12, 4, numa_nodes=[0, 1, 2, 3])
        self.assertIsNot(second, first)
        self.assertEqual(
            calls,
            [
                ([0, 1], [2, 2], 2),
                ([0, 1, 2, 3], [3, 3, 3, 3], 4),
            ],
        )
        self.assertEqual(second.spec, ([0, 1, 2, 3], [3, 3, 3, 3], 4))

        # Subsequent layers matching the new configuration share the rebuilt instance.
        second_again = moe_base._get_cpu_infer(12, 4, numa_nodes=[0, 1, 2, 3])
        self.assertIs(second_again, second)
        self.assertEqual(len(calls), 2)

        # Changing NUMA node mapping or thread distribution also triggers a rebuild.
        remapped = moe_base._get_cpu_infer(10, 4, numa_nodes=[3, 2, 1, 0])
        self.assertIsNot(remapped, second)
        self.assertEqual(remapped.spec, ([3, 2, 1, 0], [3, 3, 2, 2], 4))
        self.assertEqual(len(calls), 3)

    def test_invalid_later_config_raises_without_corrupting_cached_instance(self):
        moe_base, calls = _compile_moe_base_with_fake_ext()

        first = moe_base._get_cpu_infer(4, 2, numa_nodes=[0, 1])
        self.assertEqual(calls, [([0, 1], [2, 2], 2)])

        with self.assertRaises(ValueError):
            moe_base._get_cpu_infer(12, 4, numa_nodes=[0, 1])
        with self.assertRaises(ValueError):
            moe_base._get_cpu_infer(0, 2)
        with self.assertRaises(ValueError):
            moe_base._get_cpu_infer(4, 0)

        # Cached singleton remains intact after rejected calls.
        self.assertIs(moe_base._get_cpu_infer(4, 2, numa_nodes=[0, 1]), first)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
