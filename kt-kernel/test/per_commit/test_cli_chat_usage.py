import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.commands import chat


class TestChatUsage(unittest.TestCase):
    def test_stream_uses_server_tokens_and_stops_timing_at_last_delta(self):
        client = Mock()
        tokenizer = Mock()
        client.chat.completions.create.return_value = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content="thinking", content=None))]
            ),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="answer"))]),
            SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=42, completion_tokens=11)),
        ]

        with patch.object(chat, "console") as console, patch("time.perf_counter", side_effect=[1.0, 1.2, 2.2, 2.4]):
            result = chat._stream_response(client, "model", [], 0.5, 32, tokenizer)

        self.assertEqual(result, "answer")
        self.assertTrue(client.chat.completions.create.call_args.kwargs["stream_options"]["include_usage"])
        tokenizer.encode.assert_not_called()
        metrics = console.print.call_args.args[0]
        self.assertIn("In: 42 | Out: 11", metrics)
        self.assertIn("TPOT: 100.0ms", metrics)

    def test_stream_without_usage_keeps_local_estimates(self):
        client = Mock()
        client.chat.completions.create.return_value = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))]),
        ]

        with patch.object(chat, "console") as console:
            result = chat._stream_response(client, "model", [{"role": "user", "content": "hi"}], 0.5, 32)

        self.assertEqual(result, "hello")
        metrics = console.print.call_args.args[0]
        self.assertIn("In: ~1 | Out: ~2", metrics)
        self.assertNotIn("TPOT:", metrics)


if __name__ == "__main__":
    unittest.main()
