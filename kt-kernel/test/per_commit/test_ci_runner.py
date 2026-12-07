import os
import sys
import textwrap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci
from ci.ci_utils import TestFile, run_unittest_files


register_cpu_ci(est_time=5, suite="default")


def _write_test(tmp_path, source):
    path = tmp_path / "test_sample.py"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def test_runs_pytest_file_without_standalone_entrypoint(tmp_path):
    path = _write_test(
        tmp_path,
        """
        from pathlib import Path

        def test_executes():
            Path(__file__).with_name("executed").write_text("yes", encoding="utf-8")
        """,
    )

    result = run_unittest_files([TestFile(str(path))], timeout_per_file=30)

    assert result == 0
    assert path.with_name("executed").read_text(encoding="utf-8") == "yes"


def test_propagates_pytest_failure_without_standalone_entrypoint(tmp_path):
    path = _write_test(
        tmp_path,
        """
        def test_fails():
            assert False, "intentional failure"
        """,
    )

    result = run_unittest_files([TestFile(str(path))], timeout_per_file=30)

    assert result == -1


def test_rejects_empty_pytest_file_without_standalone_entrypoint(tmp_path):
    path = _write_test(tmp_path, '"""This file contains no tests."""\n')

    result = run_unittest_files([TestFile(str(path))], timeout_per_file=30)

    assert result == -1


def test_reports_syntax_error_without_standalone_entrypoint(tmp_path):
    path = _write_test(tmp_path, "def test_invalid(:\n    pass\n")

    result = run_unittest_files([TestFile(str(path))], timeout_per_file=30)

    assert result == -1


def test_preserves_explicit_standalone_entrypoint(tmp_path):
    path = _write_test(
        tmp_path,
        """
        from pathlib import Path

        def test_not_selected_by_standalone_entrypoint():
            raise AssertionError("the standalone entrypoint must be preserved")

        if __name__ == "__main__":
            Path(__file__).with_name("standalone").write_text("yes", encoding="utf-8")
        """,
    )

    result = run_unittest_files([TestFile(str(path))], timeout_per_file=30)

    assert result == 0
    assert path.with_name("standalone").read_text(encoding="utf-8") == "yes"
