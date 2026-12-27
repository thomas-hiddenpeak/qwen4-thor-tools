"""Cache groups, raw Chat wire validation and one-shot execution, offline."""
from contextlib import redirect_stdout
from email.message import Message
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.examples import agent_cache_demo as demo
from tools.examples.chat_client import ChatClient, ProtocolError, RemoteError
from chat_fixtures import chunk, frame, stream


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())


def response(body, text=" seed \n", finish="stop", *, suffix=b"", identity=None):
    wire = stream([{"content": text}], finish=finish,
                  identifier=identity or body["request_id"]) + suffix
    result = io.BytesIO(wire)
    result.status = 200
    result.headers = Message()
    result.headers["Content-Type"] = "text/event-stream"
    result.headers["Content-Length"] = str(len(wire))
    return result


class Cache(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "private"
        self.url = "http://localhost"
        self.enterContext(redirect_stdout(io.StringIO()))
        self.tokenizer = self.enterContext(patch.object(
            demo, "tokenizer", return_value=Tokenizer()))
        self.post = self.enterContext(patch.object(ChatClient, "_post"))

    def read(self, name):
        return json.loads((self.out / (name + ".json")).read_text())

    def test_group_and_resumed_history(self):
        demo.prepare(self.out, self.out.parent, 32768)
        self.post.assert_not_called()
        with self.assertRaises(ValueError):
            demo.prepare(self.out, self.out.parent, 8192)
        self.post.side_effect = lambda path, body, *a, **kw: response(
            body, finish="length" if "Child 2: review" in body["prompt"] else "stop")
        demo.run(self.out, self.url)
        self.assertEqual(self.post.call_count, 5)
        calls = [c.args[1] for c in self.post.call_args_list]
        self.assertTrue(all(c.args[0] == "/chat/completions"
                            for c in self.post.call_args_list))
        first, *children, last = calls
        self.assertEqual(len({b["prefix_cache_scope"] for b in calls}), 1)
        self.assertEqual(len({b["session_id"] for b in calls}), 4)
        self.assertEqual(len({b["request_id"] for b in calls}), 5)
        self.assertEqual(len({b["cancel_token"] for b in calls}), 5)
        self.assertEqual([b["prefix_cache_write_tokens"] for b in calls],
                         [32768, 0, 0, 0, 0])
        self.assertEqual(first["session_id"], last["session_id"])
        self.assertTrue(last["prompt"].startswith(first["prompt"] + " seed \n"))
        self.assertTrue(all("Child %d:\n seed \n" % i in last["prompt"]
                            for i in range(1, 4)))
        self.assertEqual(self.read("completed")["main_history"],
                         last["prompt"] + " seed \n")
        self.assertEqual(self.read("child-2.response")["finish_reason"], "length")
        self.assertEqual(self.read("main-seed.request"), first)
        with self.assertRaises(FileExistsError):
            demo.run(self.out, self.url)
        self.assertEqual(self.post.call_count, 5)

    def test_no_replay_after_failed_stream(self):
        demo.prepare(self.out, self.out.parent, 8192)
        late = frame(chunk({"content": "late"}))
        self.post.side_effect = lambda path, body, *a, **kw: response(body, suffix=late)
        with self.assertRaises(ProtocolError):
            demo.run(self.out, self.url)
        self.assertTrue((self.out / "run-started.json").is_file())
        self.assertFalse((self.out / "main-seed.response.json").exists())
        self.assertFalse((self.out / "completed.json").exists())
        with self.assertRaises(FileExistsError):
            demo.run(self.out, self.url)
        self.post.assert_called_once()

    def test_mismatched_response_and_error(self):
        self.out.mkdir()
        self.post.side_effect = lambda path, body, *a, **kw: response(
            body, identity="another-request")
        with self.assertRaises(ProtocolError):
            demo.chat(self.url, self.out, "wrong", "raw", "a"*64, "b"*64)
        self.post.side_effect = RemoteError(429, "quota")
        with self.assertRaises(RuntimeError):
            demo.chat(self.url, self.out, "failed", "raw", "a"*64, "b"*64)
        self.assertEqual(self.read("failed.error"), dict(status=429, body="quota"))
        self.assertFalse(list(self.out.glob("*.response.json")))
        self.assertEqual(self.post.call_count, 2)

    def test_changed_tokenizer_prompt_or_session_stops_before_post(self):
        demo.prepare(self.out, self.out.parent, 8192)

        class Changed(Tokenizer):
            def encode(self, text, **kw):
                return [0] * len(text.encode())

        self.tokenizer.return_value = Changed()
        with self.assertRaisesRegex(ValueError, "Tokenizer output changed"):
            demo.run(self.out, self.url)
        self.tokenizer.return_value = Tokenizer()
        (self.out / "agent-1.prompt.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Prompt changed"):
            demo.run(self.out, self.url)
        state = self.read("state")
        demo.save(self.out / "state.json", dict(state, prefix_cache_scope=["a"] * 64))
        with self.assertRaisesRegex(ValueError, "Invalid group or session"):
            demo.run(self.out, self.url)
        state["agents"][1]["session_id"] = state["agents"][0]["session_id"]
        demo.save(self.out / "state.json", state)
        with self.assertRaisesRegex(ValueError, "separate agent sessions"):
            demo.run(self.out, self.url)
        self.assertFalse((self.out / "run-started.json").exists())
        self.post.assert_not_called()

    def test_exact_token_prefix_and_slot_boundary(self):
        row = [1] * 8192
        seed = row + [0]
        demo.check_rows([seed, row, row, row], 8192)
        with self.assertRaisesRegex(ProtocolError, "uncached token"):
            demo.check_rows([row] * 4, 8192)
        for bad in (row[:-1], row[:-1] + [0], [1] * (65536 - 512 + 1)):
            with self.assertRaises(ProtocolError):
                demo.check_rows([seed, row, row, bad], 8192)
