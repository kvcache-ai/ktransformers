# SPDX-License-Identifier: Apache-2.0
"""Regression guards for SFT wrapper ``swiglu_limit`` forwarding."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]
SFT_WRAPPER_PATH = KT_KERNEL_ROOT / "python/sft/wrapper.py"
SFT_AMX_PATH = KT_KERNEL_ROOT / "python/sft/amx.py"


def _extract_swiglu_limit_expr() -> ast.expr:
    tree = ast.parse(SFT_WRAPPER_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "KTMoEWrapper"
        ):
            for kw in node.keywords:
                if kw.arg == "swiglu_limit":
                    return kw.value
    raise AssertionError("Could not find KTMoEWrapper(..., swiglu_limit=...) call")


def _extract_amx_sft_swiglu_guard() -> ast.If:
    tree = ast.parse(SFT_AMX_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "AMXSFTMoEWrapper":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    for stmt in item.body:
                        if (
                            isinstance(stmt, ast.If)
                            and "self.swiglu_limit" in ast.unparse(stmt.test)
                            and "is_mxfp4_sft_method" in ast.unparse(stmt.test)
                        ):
                            return stmt
    raise AssertionError("Could not find AMXSFTMoEWrapper.__init__ swiglu_limit guard")


class TestSftSwigluLimitForwarding(unittest.TestCase):
    def test_wrapper_forwards_swiglu_limit_for_all_expert_formats(self):
        expr = _extract_swiglu_limit_expr()
        code = compile(ast.Expression(expr), str(SFT_WRAPPER_PATH), "eval")

        for fmt in ("mxfp4", "rawint4", "bf16", "fp8", "int8", "amxint4"):
            with self.subTest(expert_weight_format=fmt):
                ns = {
                    "_text_cfg": SimpleNamespace(swiglu_limit=10.0),
                    "expert_weight_format": fmt,
                }
                self.assertEqual(eval(code, ns), 10.0)

                ns_default = {
                    "_text_cfg": SimpleNamespace(),
                    "expert_weight_format": fmt,
                }
                self.assertEqual(eval(code, ns_default), 0.0)

    def test_amx_sft_wrapper_rejects_forwarded_limit_on_unsupported_methods(self):
        expr = _extract_swiglu_limit_expr()
        expr_code = compile(ast.Expression(expr), str(SFT_WRAPPER_PATH), "eval")
        guard = _extract_amx_sft_swiglu_guard()
        fn = ast.FunctionDef(
            name="guard",
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg="self"), ast.arg(arg="method")],
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            ),
            body=[guard],
            decorator_list=[],
        )
        mod = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
        ns = {
            "is_mxfp4_sft_method": lambda m: m in ("MXFP4_SFT",),
            "is_rawint4_sft_method": lambda m: m in ("RAWINT4_SFT",),
        }
        exec(compile(mod, str(SFT_AMX_PATH), "exec"), ns)
        run_guard = ns["guard"]

        for fmt, method in (
            ("bf16", "BF16_SFT"),
            ("fp8", "AMXFP8_SFT"),
            ("int8", "AMXINT8_SFT"),
            ("amxint4", "AMXINT4_SFT"),
        ):
            with self.subTest(format=fmt, method=method):
                forwarded = eval(
                    expr_code,
                    {
                        "_text_cfg": SimpleNamespace(swiglu_limit=10.0),
                        "expert_weight_format": fmt,
                    },
                )
                with self.assertRaisesRegex(ValueError, "swiglu_limit is only supported"):
                    run_guard(SimpleNamespace(swiglu_limit=forwarded), method)

        for fmt, method in (("mxfp4", "MXFP4_SFT"), ("rawint4", "RAWINT4_SFT")):
            with self.subTest(format=fmt, method=method):
                forwarded = eval(
                    expr_code,
                    {
                        "_text_cfg": SimpleNamespace(swiglu_limit=10.0),
                        "expert_weight_format": fmt,
                    },
                )
                run_guard(SimpleNamespace(swiglu_limit=forwarded), method)


if __name__ == "__main__":
    unittest.main()
