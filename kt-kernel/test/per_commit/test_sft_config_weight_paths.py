# SPDX-License-Identifier: Apache-2.0

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

TEST_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEST_PATH))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

SFT_PATH = TEST_PATH.parent / "python" / "sft"
PACKAGE_NAME = "kt_sft_config_weight_paths_under_test"
package = ModuleType(PACKAGE_NAME)
package.__path__ = [str(SFT_PATH)]
sys.modules[PACKAGE_NAME] = package
config = importlib.import_module(f"{PACKAGE_NAME}.config")


@pytest.fixture(autouse=True)
def clean_config_environment():
    with (
        patch.dict(os.environ, {}, clear=True),
        patch.object(config, "configure_omp_threads", return_value=1),
    ):
        yield


@pytest.mark.parametrize("container_name", ["kt_config", "config"])
def test_outer_paths_fill_missing_nested_paths(container_name):
    nested = {"kt_expert_weight_format": "int8", "kt_skip_expert_loading": True}
    outer = SimpleNamespace(
        **{container_name: nested},
        kt_backend="AMXBF16",
        kt_weight_path="/models/int8",
        kt_non_expert_weight_path="/models/bf16",
        kt_skip_expert_loading=False,
    )

    resolved = config.KTConfig.from_object(outer)

    assert resolved.kt_backend == "INT8"
    assert resolved.kt_weight_path == "/models/int8"
    assert resolved.kt_non_expert_weight_path == "/models/bf16"
    assert resolved.kt_skip_expert_loading is False
    assert nested == {"kt_expert_weight_format": "int8", "kt_skip_expert_loading": True}


def test_weight_paths_use_nearest_container_with_a_value():
    nested = SimpleNamespace(config={"kt_expert_weight_format": "int8"}, kt_weight_path="/models/near")
    outer = SimpleNamespace(kt_config=nested, kt_weight_path="/models/far", kt_non_expert_weight_path="/models/bf16")

    resolved = config.KTConfig.from_object(outer)

    assert resolved.kt_weight_path == "/models/near"
    assert resolved.kt_non_expert_weight_path == "/models/bf16"


def test_nested_paths_take_precedence_over_outer_paths():
    outer = SimpleNamespace(
        kt_config={
            "kt_expert_weight_format": "int8",
            "kt_weight_path": "/models/inner",
            "kt_non_expert_weight_path": None,
        },
        kt_weight_path="/models/outer",
        kt_non_expert_weight_path="/models/bf16",
    )

    resolved = config.KTConfig.from_object(outer)

    assert resolved.kt_weight_path == "/models/inner"
    assert resolved.kt_non_expert_weight_path is None


def test_outer_path_obeys_nested_weight_format_validation():
    outer = SimpleNamespace(kt_config={"kt_expert_weight_format": "bf16"}, kt_non_expert_weight_path="/models/bf16")

    with pytest.raises(ValueError, match="kt_non_expert_weight_path is supported only"):
        config.KTConfig.from_object(outer)


def test_typed_nested_config_remains_authoritative():
    nested = config.KTConfig(kt_expert_weight_format="int8", kt_weight_path="/models/int8")
    outer = SimpleNamespace(kt_config=nested, kt_non_expert_weight_path="/models/bf16")

    assert config.KTConfig.from_object(outer) is nested
    assert nested.kt_non_expert_weight_path is None
