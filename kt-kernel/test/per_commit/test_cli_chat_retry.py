import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

from kt_kernel.cli.commands import chat as chat_cmd


class _FakeOpenAI:
    requests = []

    def __init__(self, **kwargs):
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="test-model")]))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, stream, **kwargs):
        self.requests.append([dict(m) for m in messages])
        text = f"reply-{len(self.requests)}"
        delta = SimpleNamespace(content=text, reasoning_content=None)
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=delta)])])


def _run_chat(inputs, system_prompt=None):
    _FakeOpenAI.requests = []
    scripted = iter(inputs)

    def fake_input(*args, **kwargs):
        try:
            return next(scripted)
        except StopIteration:
            raise EOFError

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *a, **k: SimpleNamespace(encode=lambda text, **kw: text.split())
    )
    with (
        patch.dict(os.environ, {"KT_LANG": "en"}),
        patch.dict(sys.modules, {"transformers": fake_transformers}),
        patch.object(chat_cmd, "HAS_OPENAI", True),
        patch.object(chat_cmd, "OpenAI", _FakeOpenAI, create=True),
        patch.object(chat_cmd.console, "input", fake_input),
    ):
        chat_cmd.chat(
            host="127.0.0.1",
            port=30000,
            model=None,
            temperature=0.7,
            max_tokens=16,
            system_prompt=system_prompt,
            save_history=False,
            history_file=None,
            stream=True,
        )
    return _FakeOpenAI.requests


class TestChatRetry(unittest.TestCase):
    def test_retry_regenerates_last_response(self):
        requests = _run_chat(["hi", "/retry", "next"])

        roles = [[m["role"] for m in req] for req in requests]
        self.assertEqual(roles, [["user"], ["user"], ["user", "assistant", "user"]])
        # The regenerated reply replaces the original one in the history.
        self.assertEqual(requests[2][1]["content"], "reply-2")

    def test_retry_without_response_does_not_generate(self):
        requests = _run_chat(["/retry"])

        self.assertEqual(requests, [])


if __name__ == "__main__":
    unittest.main()
