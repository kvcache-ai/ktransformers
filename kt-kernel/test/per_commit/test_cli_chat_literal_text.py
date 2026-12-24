import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rich.console import Console

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.commands import chat as chat_cmd

# "[i]" is a Rich style tag, "[/INST]" an unmatched closing tag and ":key:" an emoji code.
TEXT = "total += arr[i]; end with [/INST]; map a:key:b"


class TestChatLiteralText(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        console = Console(file=self.output, width=200, color_system=None)
        patcher = patch.object(chat_cmd, "console", console)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _stream(self, **delta):
        delta = SimpleNamespace(**{"content": None, "reasoning_content": None, **delta})
        client = MagicMock()
        client.chat.completions.create.return_value = [SimpleNamespace(choices=[SimpleNamespace(delta=delta)])]
        messages = [{"role": "user", "content": "hi"}]
        return chat_cmd._stream_response(client, "test-model", messages, 0.7, 16)

    def test_streamed_content_is_printed_literally(self):
        self.assertEqual(self._stream(content=TEXT), TEXT)
        self.assertIn(TEXT, self.output.getvalue())

    def test_streamed_reasoning_is_printed_literally(self):
        self._stream(reasoning_content=TEXT)
        self.assertIn(TEXT, self.output.getvalue())

    def test_history_is_printed_literally(self):
        messages = [{"role": "user", "content": TEXT}, {"role": "assistant", "content": TEXT}]
        with patch.dict(os.environ, {"KT_LANG": "en"}):
            self.assertTrue(chat_cmd._handle_command("/history", messages, 0.7, 16))

        self.assertIn(f"1. User: {TEXT}", self.output.getvalue())
        self.assertIn(f"2. Assistant: {TEXT}", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()
