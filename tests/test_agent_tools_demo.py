"""Fixed-record Chat contract. Never contacts a real server."""
from copy import deepcopy
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.examples import agent_tools_demo as demo
from tools.examples import chat_client as client
from chat_fixtures import CALL, MESSAGE, capabilities, completion, stream, tool_deltas


class DemoContracts(unittest.TestCase):
    def setUp(self):
        network = patch("urllib.request.OpenerDirector.open",
                        side_effect=AssertionError("network forbidden"))
        network.start()
        self.addCleanup(network.stop)
        root = Path(os.environ.get("Q4T_TEST_OUTPUT_DIR",
                                   demo.ROOT / "build/agent-tool-client-contracts"))
        root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / ".q4t-work/demo"
        self.patch = patch.object(demo, "ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_tool_round_trip_preserves_history_and_no_replay(self):
        requests = []
        def complete(body, sink):
            requests.append(deepcopy(body))
            sink(b"recorded response")
            message = MESSAGE if len(requests) == 1 else dict(
                role="assistant", content="831907")
            return completion(message, "tool_calls" if len(requests) == 1 else "stop",
                              body["request_id"])
        api = MagicMock()
        api.complete.side_effect = complete
        api.capabilities.return_value = capabilities()
        with patch.object(demo, "ChatClient", return_value=api):
            answer = demo.run(self.directory, "http://localhost:18096",
                              session_cache=True, max_tokens=256)
            with self.assertRaises(FileExistsError):
                demo.run(self.directory, "http://localhost:18096")
        self.assertEqual(answer, "831907")
        self.assertEqual(len(requests), 2)
        self.assertEqual([r["max_tokens"] for r in requests], [256, 256])
        self.assertEqual(requests[0]["session_id"], requests[1]["session_id"])
        self.assertNotEqual(requests[0]["cancel_token"], requests[1]["cancel_token"])
        self.assertEqual(requests[1]["messages"][-2], MESSAGE)
        self.assertEqual(requests[1]["messages"][-1]["tool_call_id"], "call-0")
        self.assertTrue((self.directory / "completed.json").is_file())
        for path in self.directory.iterdir():
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_partial_stream_never_reaches_tool_plan(self):
        api = MagicMock()
        api.capabilities.return_value = capabilities()
        def fail(body, sink):
            raw = stream(tool_deltas(), identifier=body["request_id"])
            return client.read_sse(io.BytesIO(raw[:-20]), sink=sink)
        api.complete.side_effect = fail
        with patch.object(demo, "ChatClient", return_value=api):
            with self.assertRaises(client.ProtocolError):
                demo.run(self.directory, "http://localhost:18096")
        self.assertFalse(list(self.directory.glob("*-plan.json")))
        self.assertFalse(list(self.directory.glob("*-history.json")))
        self.assertTrue((self.directory / "failed.json").is_file())
        api.complete.assert_called_once()

    def test_reject_invalid_batch_or_last_round_before_any_tool(self):
        message = deepcopy(MESSAGE)
        second = deepcopy(CALL)
        second.update(id="call-1")
        second["function"]["name"] = "unregistered"
        message["tool_calls"].append(second)
        for name, result, rounds in (("unknown", completion(message), 4),
                                      ("budget", completion(), 1)):
            directory = self.directory / name
            api = MagicMock()
            api.capabilities.return_value = capabilities()
            api.complete.return_value = result
            with patch.object(demo, "ChatClient", return_value=api):
                with self.assertRaises(client.ProtocolError):
                    demo.run(directory, "http://localhost:18096", max_rounds=rounds)
            self.assertFalse(list(directory.glob("*-tool-*-started.json")))
            self.assertFalse(list(directory.glob("*-history.json")))
            self.assertFalse((directory / "completed.json").exists())
