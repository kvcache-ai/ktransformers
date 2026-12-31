import io
import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import typer
from rich.console import Console
from typer.testing import CliRunner

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="default")

try:
    import kt_kernel  # noqa: F401
except Exception:
    _pkg = types.ModuleType("kt_kernel")
    _pkg.__path__ = [str(Path(__file__).resolve().parents[2] / "python")]
    sys.modules["kt_kernel"] = _pkg

from kt_kernel.cli.commands import bench as bench_cmd
from kt_kernel.cli.utils import console as console_utils

COMPLETE = "Benchmark complete!"


class TestCliBench(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bench_dir = self.root / "bench"
        self.bench_dir.mkdir()

    def _write_script(self, component, code):
        (self.bench_dir / f"bench_{component}.py").write_text(code, encoding="utf-8")

    def _run(self, *args):
        app = typer.Typer()
        app.command()(bench_cmd.bench)
        output = io.StringIO()
        console = Console(file=output, width=200, color_system=None, theme=console_utils.KT_THEME)
        with (
            patch.object(bench_cmd, "console", console),
            patch.object(console_utils, "console", console),
            patch.object(bench_cmd, "_find_kt_kernel_path", return_value=self.root),
            patch.dict(os.environ, {"KT_LANG": "en"}),
        ):
            result = CliRunner().invoke(app, list(args))
        return result.exit_code, output.getvalue()

    def test_successful_script_completes(self):
        self._write_script("moe", "")
        exit_code, output = self._run("--type", "moe")
        self.assertEqual(exit_code, 0)
        self.assertIn(COMPLETE, output)

    def test_failing_script_is_reported(self):
        self._write_script("moe", "raise SystemExit(3)")
        exit_code, output = self._run("--type", "moe")
        self.assertEqual(exit_code, 1)
        self.assertIn("exit code 3", output)
        self.assertNotIn(COMPLETE, output)

    def test_missing_script_is_reported(self):
        exit_code, output = self._run("--type", "mla")
        self.assertEqual(exit_code, 1)
        self.assertNotIn(COMPLETE, output)

    def test_all_runs_every_component_and_reports_one_failure(self):
        marker = self.root / "attention-ran"
        self._write_script("moe", "raise SystemExit(3)")
        self._write_script("mla", "")
        self._write_script("linear", "")
        self._write_script("attention", f"open({str(marker)!r}, 'w').close()")
        exit_code, output = self._run()
        self.assertEqual(exit_code, 1)
        self.assertTrue(marker.exists())
        self.assertNotIn(COMPLETE, output)

    def test_unimplemented_inference_benchmark_is_reported(self):
        exit_code, output = self._run("--type", "inference", "--model", "some-model")
        self.assertEqual(exit_code, 1)
        self.assertNotIn(COMPLETE, output)

    def test_output_file_is_not_claimed_to_be_saved(self):
        self._write_script("moe", "")
        target = self.root / "results.json"
        exit_code, output = self._run("--type", "moe", "--output", str(target))
        self.assertEqual(exit_code, 0)
        self.assertFalse(target.exists())
        self.assertNotIn("Results saved", output)
        self.assertIn("--output is not supported", output)


if __name__ == "__main__":
    unittest.main()
