import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="default")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.merge_cpu_weights import write_shards


@pytest.mark.parametrize("count", [2, 4, 5])
def test_flush_keeps_only_incomplete_shard(tmp_path, count):
    tensors = {f"weight_{i}": torch.tensor([i]) for i in range(count)}
    pending = tensors.copy()
    counter = {"shard": 1, "max_tensors": 2}

    write_shards(pending, str(tmp_path), counter)
    assert len(pending) == count % 2

    write_shards(pending, str(tmp_path), counter, keep_remainder=False)
    assert not pending
    shards = sorted(tmp_path.glob("model-*.safetensors"))
    assert len(shards) == (count + 1) // 2
    assert counter["shard"] == len(shards) + 1
    for shard in shards:
        batch = load_file(shard)
        assert 0 < len(batch) <= 2
        for key, value in batch.items():
            assert torch.equal(value, tensors.pop(key))
    assert not tensors
