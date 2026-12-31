# SPDX-License-Identifier: Apache-2.0

import errno
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest


SFT_PATH = Path(__file__).resolve().parents[2] / "python" / "sft"
SPEC = importlib.util.spec_from_file_location(
    "kt_sft_ephemeral_under_test", SFT_PATH / "ephemeral.py"
)
assert SPEC is not None and SPEC.loader is not None
ephemeral = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ephemeral
SPEC.loader.exec_module(ephemeral)


def _make_staging(tmp_path: Path, run_id: str = "pytest-run") -> Path:
    staging = tmp_path / f"kt-int8-{run_id}.staging"
    staging.mkdir(mode=0o700)
    for layer_idx in (3, 4):
        for numa_idx in range(2):
            numa = staging / f"_layer_{layer_idx}" / f"_numa_{numa_idx}"
            numa.mkdir(parents=True)
            for projection in ("gate", "up", "down"):
                for expert_idx in range(2):
                    for kind in ("quant", "scale"):
                        path = numa / f"INT8_{projection}_{expert_idx}_1Byte_{kind}_.kt"
                        path.write_bytes(bytes([layer_idx + numa_idx + expert_idx + 1]))
    return staging


def _publish(tmp_path: Path, monkeypatch, run_id: str = "pytest-run") -> Path:
    monkeypatch.setattr(ephemeral, "_EPHEMERAL_BASE", tmp_path)
    return _publish_staging(_make_staging(tmp_path, run_id), run_id)


def _publish_staging(staging, run_id="pytest-run"):
    return ephemeral.publish_ephemeral_int8_weights(
        staging,
        run_id=run_id,
        layer_indices=[3, 4],
        numa_count=2,
        expert_num=2,
        hidden_size=8,
        intermediate_size=16,
    )


def _open(ready: Path):
    return ephemeral.EphemeralKTWeightStore.open(
        ready,
        layer_indices=[3, 4],
        numa_count=2,
        expert_num=2,
        hidden_size=8,
        intermediate_size=16,
    )


def test_ephemeral_int8_publish_consume_and_finish(tmp_path, monkeypatch):
    ready = _publish(tmp_path, monkeypatch)
    assert ready.name == "kt-int8-pytest-run"
    assert (ready / ephemeral.MANIFEST_NAME).is_file()

    store = _open(ready)
    store.consume_layer(3)
    assert not (ready / "_layer_3").exists()
    assert (ready / "_layer_4").is_dir()
    store.consume_layer(4)
    store.finish()
    assert not ready.exists()


def test_ephemeral_manifest_rejects_tampered_size(tmp_path, monkeypatch):
    ready = _publish(tmp_path, monkeypatch)
    target = next((ready / "_layer_3").rglob("*.kt"))
    target.write_bytes(b"changed-size")
    with pytest.raises(ValueError, match="size mismatch"):
        _open(ready)


def test_ephemeral_publish_requires_complete_exact_file_set(tmp_path, monkeypatch):
    monkeypatch.setattr(ephemeral, "_EPHEMERAL_BASE", tmp_path)
    staging = _make_staging(tmp_path)
    next((staging / "_layer_3").rglob("*.kt")).unlink()
    with pytest.raises(ValueError, match="missing 1 INT8 files"):
        ephemeral.publish_ephemeral_int8_weights(
            staging,
            run_id="pytest-run",
            layer_indices=[3, 4],
            numa_count=2,
            expert_num=2,
            hidden_size=8,
            intermediate_size=16,
        )


def test_cleanup_never_deletes_unlisted_files(tmp_path, monkeypatch):
    ready = _publish(tmp_path, monkeypatch)
    store = _open(ready)
    unlisted = ready / "do-not-delete.txt"
    unlisted.write_text("owned by somebody else", encoding="utf-8")
    store.cleanup()
    assert unlisted.read_text(encoding="utf-8") == "owned by somebody else"
    assert ready.exists()
    unlisted.unlink()
    ready.rmdir()


def test_ephemeral_root_must_be_private_and_run_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr(ephemeral, "_EPHEMERAL_BASE", tmp_path)
    staging = _make_staging(tmp_path)
    os.chmod(staging, 0o770)
    with pytest.raises(PermissionError, match="group- or world-writable"):
        ephemeral.publish_ephemeral_int8_weights(
            staging,
            run_id="pytest-run",
            layer_indices=[3, 4],
            numa_count=2,
            expert_num=2,
            hidden_size=8,
            intermediate_size=16,
        )


@pytest.mark.parametrize("run_id", ["../escape", "short", "contains space"])
def test_ephemeral_run_id_is_validated_before_path_construction(run_id):
    with pytest.raises(ValueError, match="run_id"):
        ephemeral.validate_ephemeral_run_id(run_id)


def test_stale_staging_lease_can_be_reclaimed(tmp_path, monkeypatch):
    monkeypatch.setattr(ephemeral, "_EPHEMERAL_BASE", tmp_path)
    staging = _make_staging(tmp_path)
    ephemeral.write_ephemeral_staging_lease(
        staging,
        run_id="pytest-run",
        producer_pid=2**30,
    )
    assert ephemeral.reclaim_stale_ephemeral_int8_staging(
        staging,
        run_id="pytest-run",
    )
    assert not staging.exists()


def test_live_staging_lease_is_never_reclaimed(tmp_path, monkeypatch):
    monkeypatch.setattr(ephemeral, "_EPHEMERAL_BASE", tmp_path)
    staging = _make_staging(tmp_path)
    ephemeral.write_ephemeral_staging_lease(
        staging,
        run_id="pytest-run",
        producer_pid=os.getpid(),
    )
    assert not ephemeral.reclaim_stale_ephemeral_int8_staging(
        staging,
        run_id="pytest-run",
    )
    assert staging.exists()


@pytest.fixture
def leased(tmp_path, monkeypatch):
    monkeypatch.setattr(ephemeral, "_EPHEMERAL_BASE", tmp_path)
    staging = _make_staging(tmp_path)
    # Simulate the converter having exited before its parent publishes.
    ephemeral.write_ephemeral_staging_lease(staging, run_id="pytest-run", producer_pid=2**30)
    return staging


def _reclaim(staging):
    return ephemeral.reclaim_stale_ephemeral_int8_staging(staging, run_id="pytest-run")


@pytest.mark.parametrize("error", [None, PermissionError, OSError])
def test_missing_proc_entry_does_not_prove_exit(leased, monkeypatch, error):
    def probe(pid, sig):
        assert (pid, sig) == (2**30, 0)
        if error:
            raise error

    monkeypatch.setattr(os, "kill", probe)
    assert not _reclaim(leased)
    assert leased.is_dir()


@pytest.mark.parametrize("point", ["scan", "manifest", "full", "rename"])
def test_interrupted_publication_is_reclaimable(leased, monkeypatch, point):
    def stop(*args, **kwargs):
        if point == "full":
            raise OSError(errno.ENOSPC, "full")
        raise InterruptedError

    def exited(pid, sig):
        assert (pid, sig) == (os.getpid(), 0)
        raise ProcessLookupError

    if point == "rename":
        replace = os.replace

        def before_rename(src, dst):
            if src == leased:
                assert not (leased / ephemeral.STAGING_LEASE_NAME).exists()
                stop()
            replace(src, dst)

        monkeypatch.setattr(os, "replace", before_rename)
    else:
        monkeypatch.setattr(ephemeral, "_scan_layer" if point == "scan" else "_atomic_write_manifest", stop)
    with pytest.raises(OSError if point == "full" else InterruptedError) as exc:
        _publish_staging(leased)
    if point == "full":
        assert exc.value.errno == errno.ENOSPC
        assert not (leased / ephemeral.STAGING_LEASE_NAME).exists()
    assert not _reclaim(leased)
    monkeypatch.setattr(os, "kill", exited)
    assert _reclaim(leased)
    assert not leased.exists()


@pytest.mark.parametrize("full_at", [None, ephemeral.STAGING_LEASE_NAME, ephemeral.MANIFEST_NAME])
@pytest.mark.parametrize("interrupt", [False, True])
def test_publish_and_reuse_run_id(leased, monkeypatch, full_at, interrupt):
    ready = leased.with_name("kt-int8-pytest-run")
    files = {p.relative_to(leased): p.stat().st_ino for p in leased.rglob("*.kt")}
    lease = leased / ephemeral.STAGING_LEASE_NAME
    replace = os.replace

    def publish(src, dst):
        if dst.name == full_at and lease.exists():
            raise OSError(errno.ENOSPC, "full")
        if dst.name == ephemeral.MANIFEST_NAME:
            assert not _reclaim(leased)
        replace(src, dst)
        if dst == ready and interrupt:
            raise InterruptedError("published")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", publish)
        if interrupt:
            with pytest.raises(InterruptedError, match="published"):
                _publish_staging(leased)
        else:
            assert _publish_staging(leased) == ready
    assert not leased.exists()
    assert {p.relative_to(ready): p.stat().st_ino for p in ready.rglob("*.kt")} == files
    store = _open(ready)
    store.consume_layer(3)
    store.consume_layer(4)
    store.finish()
    assert not ready.exists()
    leased.mkdir()


@pytest.mark.parametrize("case", ["missing", "run", "contents", "symlink", "multiple", "handoff"])
def test_marker_ownership(leased, case):
    lease = leased / ephemeral.STAGING_LEASE_NAME
    run_id = "other-run" if case == "run" else "pytest-run"
    marker = leased / f".kt-publisher-v{ephemeral.SCHEMA_VERSION}-{os.getuid()}-{run_id}.{os.getpid()}"
    if case == "handoff":
        marker.touch()
        assert not _reclaim(leased)
        return
    lease.unlink()
    if case == "symlink":
        marker.symlink_to(leased / "missing")
    elif case != "missing":
        marker.write_bytes(b"x" if case == "contents" else b"")
        if case == "multiple":
            marker.with_suffix(".123456").touch()
    with pytest.raises(RuntimeError):
        _reclaim(leased)
    assert leased.exists()


@pytest.mark.parametrize("case", ["run_id", "state", "symlink", "extra", "layer", "count", "size"])
def test_reclaim_refuses_invalid_manifest(leased, case):
    _publish_staging(leased).rename(leased)
    manifest = leased / ephemeral.MANIFEST_NAME
    data = json.loads(manifest.read_text())
    data["producer_pid"] = 2**30
    if case in ("run_id", "state"):
        data[case] = "invalid"
    elif case == "count":
        data["expert_num"] += 1
    elif case == "size":
        data["layers"][0]["files"][0]["size_bytes"] += 1
    manifest.write_text(json.dumps(data))
    if case == "symlink":
        target = manifest.rename(leased.parent / "other")
        manifest.symlink_to(target)
    elif case in ("extra", "layer"):
        root = leased if case == "extra" else leased / "_layer_3" / "_numa_0"
        (root / "unlisted").touch()
    with pytest.raises((RuntimeError, ValueError)):
        _reclaim(leased)
    assert len(list(leased.rglob("*.kt"))) == 48


@pytest.mark.parametrize("symlink", [False, True])
def test_reader_rejects_unlisted_lease(tmp_path, monkeypatch, symlink):
    ready = _publish(tmp_path, monkeypatch)
    lease = ready / ephemeral.STAGING_LEASE_NAME
    if symlink:
        lease.symlink_to(tmp_path / "other")
    record = json.loads((ready / ephemeral.MANIFEST_NAME).read_text())
    record["producer_pid"] = 2**30
    lease.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        _open(ready)
    assert json.loads(lease.read_text()) == record
