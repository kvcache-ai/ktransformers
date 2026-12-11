import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.commands import chat as chat_cmd


class TestChatClear(unittest.TestCase):
    def _clear(self, messages):
        with patch.dict(os.environ, {"KT_LANG": "en"}):
            self.assertTrue(chat_cmd._handle_command("/clear", messages, 0.7, 16))

    def test_clear_keeps_system_prompt(self):
        messages = [
            {"role": "system", "content": "You are a pirate."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "arr"},
        ]
        self._clear(messages)

        self.assertEqual(messages, [{"role": "system", "content": "You are a pirate."}])

    def test_clear_without_system_prompt_empties_history(self):
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        self._clear(messages)

        self.assertEqual(messages, [])


if __name__ == "__main__":
    unittest.main()
