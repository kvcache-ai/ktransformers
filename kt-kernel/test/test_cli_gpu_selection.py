import pytest

from kt_kernel.cli.utils import run_interactive


@pytest.mark.parametrize("invalid,required", [(",", None), ("0,0", None), ("1,1", 2)])
def test_gpu_selection_retries_until_distinct_devices(monkeypatch, invalid, required):
    devices = [{"id": i, "name": "GPU", "free_vram_gb": 8, "total_vram_gb": 8} for i in range(2)]
    monkeypatch.setattr(run_interactive, "get_gpu_info", lambda: devices)
    answers = iter([invalid, "1,0"])
    monkeypatch.setattr(run_interactive.Prompt, "ask", lambda *args, **kwargs: next(answers))

    assert run_interactive.select_gpus_and_tp(required, saved_mem_fraction=0.8) == ([1, 0], 2, 0.8)
