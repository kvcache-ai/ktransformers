# SPDX-License-Identifier: Apache-2.0
"""Intel XPU auto-detection through both build entry points: ``install.sh build`` and ``pip install .``.

Both entry points end in setup.py, so each case runs the real install.sh and setup.py with the same
environment: a ``python3`` whose torch reports an XPU, the SYCL and Level Zero dev files the XPU
branch needs, and a ``cmake`` that records its configure arguments instead of building.
"""

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="default")

KT_KERNEL = Path(__file__).resolve().parents[2]
XPU_ON = "-DKTRANSFORMERS_USE_XPU=ON"
XPU_OFF = "-DKTRANSFORMERS_USE_XPU=OFF"
MULTI_VARIANT_COUNT = 6
TIMEOUT_S = 100

_cuda_toolkit_visible = bool(
    os.environ.get("CUDA_HOME") or shutil.which("nvcc") or Path("/usr/local/cuda/bin/nvcc").exists()
)
# With a CUDA toolkit present both entry points pick CUDA, which hides the XPU decision under test.
needs_no_cuda = pytest.mark.skipif(_cuda_toolkit_visible, reason="a CUDA toolkit is visible on this host")
# install.sh only runs XPU detection in its x86 branch.
needs_x86 = pytest.mark.skipif(platform.machine().lower() not in ("x86_64", "amd64"), reason="x86-only path")

_FAKE_PYTHON = """\
#!{real}
import json, os, sys
args = sys.argv[1:]
real = os.environ["XPU_TEST_REAL_PYTHON"]
if args[:1] == ["-c"] and "torch.xpu.is_available()" in args[1]:
    sys.exit(0)  # install.sh's and setup.py's torch.xpu probe: report an XPU
if args[:1] == ["-c"] and "sys.prefix" in args[1] and os.environ.get("XPU_TEST_PY_PREFIX"):
    print(os.environ["XPU_TEST_PY_PREFIX"])  # install.sh asking where the build interpreter lives
    sys.exit(0)
if args[:2] == ["-m", "pip"]:
    env = {{k: v for k, v in os.environ.items() if k.startswith("CPUINFER_")}}
    with open(os.environ["XPU_TEST_EVENTS"], "a") as f:
        f.write(json.dumps({{"kind": "pip", "args": args, "env": env}}) + "\\n")
    os.execv(real, [real, os.environ["XPU_TEST_DRIVER"]])  # what pip would do next: run setup.py
os.execv(real, [real, *args])
"""

_FAKE_CMAKE = """\
#!{real}
import json, os, sys
with open(os.environ["XPU_TEST_EVENTS"], "a") as f:
    f.write(json.dumps({{"kind": "cmake", "args": sys.argv[1:]}}) + "\\n")
if sys.argv[1:2] == ["--version"]:
    print("cmake version 3.28.0")
"""

# `uname -m` for install.sh's architecture branch; XPU_TEST_ARCH fakes another host.
_FAKE_UNAME = """\
#!/bin/sh
if [ -n "${{XPU_TEST_ARCH:-}}" ] && [ "$1" = "-m" ]; then echo "$XPU_TEST_ARCH"; exit 0; fi
exec {real} "$@"
"""

# Runs setup.py the way pip's build backend would, with the torch.xpu probe going to the fake python3.
_DRIVER = """\
import os, platform, runpy, sys
if os.environ.get("XPU_TEST_ARCH"):
    platform.machine = lambda: os.environ["XPU_TEST_ARCH"]  # setup.py's architecture checks
setup_py = os.environ["XPU_TEST_SETUP_PY"]
sys.executable = os.environ["XPU_TEST_FAKE_PYTHON"]
sys.prefix = os.environ.get("XPU_TEST_PY_PREFIX") or sys.prefix
os.chdir(os.path.dirname(setup_py))
sys.argv = [setup_py, "build_ext", "--build-temp", os.environ["XPU_TEST_BUILD_TEMP"],
            "--build-lib", os.environ["XPU_TEST_BUILD_LIB"]]
runpy.run_path(setup_py, run_name="__main__")
"""


@pytest.fixture
def build_env(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, body in (("python3", _FAKE_PYTHON), ("cmake", _FAKE_CMAKE)):
        (tools / name).write_text(body.format(real=sys.executable))
        (tools / name).chmod(0o755)
    (tools / "uname").write_text(_FAKE_UNAME.format(real=shutil.which("uname")))
    (tools / "uname").chmod(0o755)
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER)

    sycl = tmp_path / "oneapi-compiler"
    conda = tmp_path / "conda-env"
    for path in (
        sycl / "include/sycl/sycl.hpp",
        sycl / "include/level_zero/ze_api.h",
        conda / "include/level_zero/ze_api.h",
        conda / "lib/libze_loader.so",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    # Copy install.sh so its build-directory cleanup cannot touch the checkout.
    installer = tmp_path / "kt-kernel"
    installer.mkdir()
    shutil.copy2(KT_KERNEL / "install.sh", installer / "install.sh")

    scrub = ("CPUINFER_", "KT_", "CMAKE_ARGS", "SYCL_ROOT", "CMPLR_ROOT", "ONEAPI_ROOT", "LEVEL_ZERO_ROOT")
    env = {k: v for k, v in os.environ.items() if not k.startswith(scrub)}
    env.update(
        PATH=str(tools) + os.pathsep + env["PATH"],
        CONDA_PREFIX=str(conda),
        CPUINFER_SYCL_ROOT=str(sycl),
        CPUINFER_PARALLEL="1",
        XPU_TEST_EVENTS=str(tmp_path / "events.jsonl"),
        XPU_TEST_REAL_PYTHON=sys.executable,
        XPU_TEST_FAKE_PYTHON=str(tools / "python3"),
        XPU_TEST_DRIVER=str(driver),
        XPU_TEST_SETUP_PY=str(KT_KERNEL / "setup.py"),
        XPU_TEST_BUILD_TEMP=str(tmp_path / "build-temp"),
        XPU_TEST_BUILD_LIB=str(tmp_path / "build-lib"),
    )
    return installer, env


def run_entry(build_env, entry, extra, drop=()):
    installer, env = build_env
    env = {k: v for k, v in (env | extra).items() if k not in drop}
    if entry == "install.sh":
        cmd = ["bash", str(installer / "install.sh"), "build"]
    else:
        cmd = [env["XPU_TEST_FAKE_PYTHON"], "-m", "pip", "install", "."]
    result = subprocess.run(cmd, cwd=installer, env=env, text=True, capture_output=True, timeout=TIMEOUT_S)
    events_file = Path(env["XPU_TEST_EVENTS"])
    events = [json.loads(line) for line in events_file.read_text().splitlines()] if events_file.exists() else []
    pip = [e for e in events if e["kind"] == "pip"]
    configures = [
        e["args"] for e in events if e["kind"] == "cmake" and e["args"][:1] not in (["--version"], ["--build"])
    ]
    output = result.stdout + result.stderr
    assert len(pip) == 1, output
    return pip[0]["env"], configures, output


ENTRIES = [pytest.param("install.sh", marks=needs_x86), "pip"]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("spelling", ["1", "ON", "true"])
def test_multi_variant_build_does_not_auto_enable_xpu(build_env, entry, spelling):
    env, configures, output = run_entry(build_env, entry, {"CPUINFER_BUILD_ALL_VARIANTS": spelling})
    assert env.get("CPUINFER_USE_XPU") in (None, "0"), output
    assert len(configures) == MULTI_VARIANT_COUNT, output
    assert not any(XPU_ON in args for args in configures), output
    assert "multi-variant" in output


@pytest.mark.parametrize("entry", ENTRIES)
def test_multi_variant_build_keeps_an_explicit_xpu_opt_in(build_env, entry):
    extra = {"CPUINFER_BUILD_ALL_VARIANTS": "1", "CPUINFER_USE_XPU": "1"}
    env, configures, output = run_entry(build_env, entry, extra)
    assert env["CPUINFER_USE_XPU"] == "1", output
    assert len(configures) == MULTI_VARIANT_COUNT, output
    assert all(XPU_ON in args for args in configures), output


@needs_no_cuda
@pytest.mark.parametrize("entry", ENTRIES)
def test_single_variant_build_auto_enables_xpu(build_env, entry):
    # Positive control: the same environment without CPUINFER_BUILD_ALL_VARIANTS enables the bridge,
    # so the multi-variant cases above are not passing because detection never fires.
    env, configures, output = run_entry(build_env, entry, {})
    assert len(configures) == 1, output
    assert XPU_ON in configures[0], output
    if entry == "install.sh":
        assert env["CPUINFER_USE_XPU"] == "1", output


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("spelling", ["True", " enabled ", "Y"])
def test_other_backend_spellings_keep_xpu_off(build_env, entry, spelling):
    # setup.py reads CPUINFER_USE_ROCM with _env_get_bool(); install.sh must accept the same spellings,
    # or it enables XPU next to ROCm and setup.py aborts with "mutually exclusive".
    env, configures, output = run_entry(build_env, entry, {"CPUINFER_USE_ROCM": spelling})
    assert "mutually exclusive" not in output, output
    assert len(configures) == 1, output
    assert "-DKTRANSFORMERS_USE_ROCM=ON" in configures[0], output
    assert XPU_ON not in configures[0], output
    if entry == "install.sh":
        assert env["CPUINFER_USE_XPU"] == "0", output


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("opt_out", ["0", "OFF", " false "])
def test_cuda_opt_out_with_nvcc_installed_still_auto_enables_xpu(build_env, entry, opt_out):
    # A CUDA toolkit on PATH only matters while CPUINFER_USE_CUDA is unset, as in setup.py.
    installer, env = build_env
    tools = Path(env["PATH"].split(os.pathsep)[0])
    (tools / "nvcc").write_text("#!/bin/sh\nexit 0\n")
    (tools / "nvcc").chmod(0o755)
    env_out, configures, output = run_entry(build_env, entry, {"CPUINFER_USE_CUDA": opt_out})
    assert len(configures) == 1, output
    assert XPU_ON in configures[0], output
    assert "-DKTRANSFORMERS_USE_CUDA=ON" not in configures[0], output
    if entry == "install.sh":
        assert env_out["CPUINFER_USE_XPU"] == "1", output


@needs_no_cuda
@pytest.mark.parametrize("entry", ENTRIES)
def test_level_zero_under_python_prefix_and_oneapi_lib_is_accepted(build_env, entry, tmp_path):
    # Headers only under the build interpreter's prefix, the loader only in the oneAPI root's lib/:
    # setup.py accepts both, so install.sh must not veto the build with CPUINFER_USE_XPU=0.
    # (The host's own /usr Level Zero, if any, is also visible here, so this case only discriminates
    # on hosts without one.)
    installer, env = build_env
    sycl = Path(env["CPUINFER_SYCL_ROOT"])
    (sycl / "include/level_zero/ze_api.h").unlink()
    (sycl / "lib").mkdir(parents=True, exist_ok=True)
    (sycl / "lib/libze_loader.so").write_text("")
    prefix = tmp_path / "py-prefix"
    (prefix / "include/level_zero").mkdir(parents=True)
    (prefix / "include/level_zero/ze_api.h").write_text("")
    extra = {"XPU_TEST_PY_PREFIX": str(prefix)}
    env_out, configures, output = run_entry(build_env, entry, extra, drop=("CONDA_PREFIX",))
    assert len(configures) == 1, output
    assert XPU_ON in configures[0], output
    if entry == "install.sh":
        assert env_out["CPUINFER_USE_XPU"] == "1", output


@needs_no_cuda
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("opt_out", ["0", "OFF"])
def test_xpu_opt_out_is_passed_to_cmake(build_env, entry, opt_out):
    # CPUINFER_FORCE_REBUILD=0 reuses the CMake cache, where an earlier XPU build left KTRANSFORMERS_USE_XPU=ON;
    # only an explicit OFF on the command line replaces it. This fake host would auto-enable XPU otherwise.
    extra = {"CPUINFER_USE_XPU": opt_out, "CPUINFER_FORCE_REBUILD": "0"}
    _, configures, output = run_entry(build_env, entry, extra)
    assert len(configures) == 1, output
    assert XPU_OFF in configures[0] and XPU_ON not in configures[0], output


OTHER_BACKENDS_OFF = [
    f"-DKTRANSFORMERS_USE_{name}=OFF" for name in ("CUDA", "SYCL", "ROCM", "MUSA", "MACA", "ASCEND_NPU")
]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_reused_cache_cannot_keep_another_backend_on(build_env, entry):
    # CPUINFER_FORCE_REBUILD=0 reuses the CMake cache, where an earlier CUDA build left KTRANSFORMERS_USE_CUDA=ON.
    # An XPU build has to pass every other backend as OFF, or CMake gets two backends and rejects them.
    extra = {"CPUINFER_USE_XPU": "1", "CPUINFER_USE_CUDA": "0", "CPUINFER_FORCE_REBUILD": "0"}
    _, configures, output = run_entry(build_env, entry, extra)
    assert len(configures) == 1, output
    assert XPU_ON in configures[0], output
    assert all(flag in configures[0] for flag in OTHER_BACKENDS_OFF), output


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "cmake_args",
    [
        "-DKTRANSFORMERS_USE_ROCM=ON",
        "-DKTRANSFORMERS_USE_ROCM:BOOL=1",
        "-D KTRANSFORMERS_USE_ROCM=true",
        "-DKT_TEST_UNUSED=1\n-DKTRANSFORMERS_USE_ROCM=ON",  # on a later line
    ],
)
def test_backend_chosen_in_cmake_args_keeps_xpu_off(build_env, entry, cmake_args):
    # This fake host would auto-enable XPU. A backend chosen in CMAKE_ARGS is as explicit as CPUINFER_USE_ROCM
    # (and wins on the CMake command line), so XPU must stay off next to it, as it does next to the variable.
    env, configures, output = run_entry(build_env, entry, {"CMAKE_ARGS": cmake_args})
    assert "mutually exclusive" not in output, output
    assert len(configures) == 1, output
    assert "-DKTRANSFORMERS_USE_ROCM=ON" in configures[0] and XPU_ON not in configures[0], output
    if entry == "install.sh":
        assert env["CPUINFER_USE_XPU"] == "0", output


@needs_no_cuda
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("cmake_args", [XPU_OFF, "-DKTRANSFORMERS_USE_XPU:BOOL=no"])
def test_xpu_opt_out_in_cmake_args_is_honoured(build_env, entry, cmake_args):
    env, configures, output = run_entry(build_env, entry, {"CMAKE_ARGS": cmake_args})
    assert len(configures) == 1, output
    assert XPU_OFF in configures[0] and XPU_ON not in configures[0], output
    if entry == "install.sh":
        assert env["CPUINFER_USE_XPU"] == "0", output


@pytest.mark.parametrize("entry", ENTRIES)
def test_xpu_chosen_in_cmake_args_keeps_cuda_auto_detection_off(build_env, entry):
    # With nvcc on PATH, an unset CPUINFER_USE_CUDA auto-enables CUDA; an XPU request in CMAKE_ARGS must turn
    # that off as CPUINFER_USE_XPU=1 does, or CMake gets both backends.
    installer, env = build_env
    tools = Path(env["PATH"].split(os.pathsep)[0])
    (tools / "nvcc").write_text("#!/bin/sh\nexit 0\n")
    (tools / "nvcc").chmod(0o755)
    env_out, configures, output = run_entry(build_env, entry, {"CMAKE_ARGS": XPU_ON})
    assert "mutually exclusive" not in output, output
    assert len(configures) == 1, output
    assert XPU_ON in configures[0] and "-DKTRANSFORMERS_USE_CUDA=ON" not in configures[0], output
    if entry == "install.sh":
        assert env_out["CPUINFER_USE_XPU"] == "1", output


ASCEND_ON = "-DKTRANSFORMERS_USE_ASCEND_NPU=ON"


def _fake_arm_host_with_cann(tmp_path):
    """Env for an aarch64 host with a CANN toolkit, which setup.py and install.sh take as an Ascend host."""
    cann = tmp_path / "cann"
    (cann / "include/acl").mkdir(parents=True)
    (cann / "include/acl/acl_rt.h").write_text("")
    return {"XPU_TEST_ARCH": "aarch64", "ASCEND_TOOLKIT_HOME": str(cann)}


@needs_no_cuda
@pytest.mark.parametrize("entry", ["install.sh", "pip"])
def test_xpu_request_keeps_ascend_auto_detection_off_on_arm(build_env, entry, tmp_path):
    # An ARM host with CANN installed auto-enables Ascend. An explicit CPUINFER_USE_XPU=1 has to turn that off,
    # as it turns off CUDA auto-detection, or setup.py aborts with "mutually exclusive".
    arm = _fake_arm_host_with_cann(tmp_path)

    _, configures, output = run_entry(build_env, entry, arm)  # control: the fake ARM host really selects Ascend
    assert len(configures) == 1 and ASCEND_ON in configures[0], output

    Path(build_env[1]["XPU_TEST_EVENTS"]).unlink()
    _, configures, output = run_entry(build_env, entry, arm | {"CPUINFER_USE_XPU": "1"})
    assert "mutually exclusive" not in output, output
    assert len(configures) == 1, output
    assert XPU_ON in configures[0] and ASCEND_ON not in configures[0], output


@needs_no_cuda
@pytest.mark.parametrize("entry", ["install.sh", "pip"])
@pytest.mark.parametrize("ascend", ["1", "0"])
def test_explicit_ascend_choice_is_kept_next_to_xpu_on_arm(build_env, entry, ascend, tmp_path):
    # Only an unset CPUINFER_USE_ASCEND_NPU defaults to off next to CPUINFER_USE_XPU=1. An explicit 1 is kept
    # and reported as conflicting, never silently replaced by XPU; an explicit 0 builds XPU alone.
    arm = _fake_arm_host_with_cann(tmp_path)
    _, configures, output = run_entry(
        build_env, entry, arm | {"CPUINFER_USE_XPU": "1", "CPUINFER_USE_ASCEND_NPU": ascend}
    )
    if ascend == "1":
        assert "mutually exclusive" in output and "ASCEND" in output and "XPU" in output, output
        assert configures == [], output
    else:
        assert "mutually exclusive" not in output, output
        assert len(configures) == 1, output
        assert XPU_ON in configures[0] and ASCEND_ON not in configures[0], output


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
