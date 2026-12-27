"""Source clients in an independent checkout, without a codec or service."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.examples import vision_input as media, vision_query as query
from tools.examples.chat_client import Completion, ProtocolError


class Vision(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "frame.png"
        self.image.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
        self.key = self.root / "key"
        self.key.write_text("example-key\n")
        self.key.chmod(0o600)
        self.schema = ROOT / "tools/examples/vision_direction.schema.json"

    def test_isolated_commands_from_another_directory(self):
        for name in ("vision_query", "vision_input", "agent_cache_demo"):
            command = ROOT / "tools/examples" / (name + ".py")
            subprocess.run([sys.executable, "-ISB", command, "--help"],
                           cwd=self.root, check=True, timeout=10, capture_output=True)

    def test_key_is_bounded_private_and_local(self):
        self.assertEqual(query.read_key(self.key), "example-key")
        self.key.chmod(0o640)
        with self.assertRaises(ProtocolError):
            query.read_key(self.key)
        self.key.chmod(0o600)
        with patch.object(os, "geteuid", return_value=-1), self.assertRaises(ProtocolError):
            query.read_key(self.key)
        link = self.root / "link"
        link.symlink_to(self.key)
        with self.assertRaises(OSError):
            query.read_key(link)
        fifo = self.root / "pipe"
        os.mkfifo(fifo, mode=0o600)
        with self.assertRaises(ProtocolError):
            query.read_key(fifo)
        self.key.write_bytes(b"a"*4097)
        with self.assertRaises(ProtocolError):
            query.read_key(self.key)
        self.key.write_bytes(b"\xff")
        with self.assertRaisesRegex(ValueError, "^Invalid API key encoding$"):
            query.read_key(self.key)

    def test_cli_and_explicit_schema(self):
        argv = ["vision_query", "--question", "Direction?", "--image", str(self.image),
                "--schema-file", str(self.schema), "--max-tokens", "768",
                "--api-key-file", str(self.key), "--no-stream"]
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", io.StringIO()), \
                patch.object(query, "ChatClient") as client, \
                patch.object(query, "query", return_value={}) as call:
            query.main()
        self.assertEqual(client.call_args.kwargs["api_key"], "example-key")
        body = call.call_args.args[1]
        self.assertFalse(body["stream"])
        self.assertEqual(body["max_tokens"], 768)
        parts = body["messages"][-1]["content"]
        self.assertIn("moves RIGHT", parts[-1]["text"])
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(body["response_format"]["json_schema"]["schema"],
                         json.loads(self.schema.read_text()))

    def test_expansion_usage_and_terminal(self):
        body = query.build_request("Describe", [self.image])
        client = Mock()
        caps = dict(runtime=dict(media_enabled=False), protocol_source_sha256="a"*64)
        client.capabilities.return_value = caps
        with self.assertRaises(ProtocolError):
            query.query(client, body)
        client.preflight.assert_not_called()
        caps["runtime"]["media_enabled"] = True
        pre = dict(prompt_tokens=415, media={})
        client.preflight.return_value = pre
        with self.assertRaises(ProtocolError):
            query.query(client, body)
        client.complete.assert_not_called()
        client.preflight.assert_called_once_with(body, protocol_sha256="a"*64)
        pre["media"]["token_ids"] = "expanded_for_inference"
        for n, finish in [(415, "stop"), (416, "stop"), (415, "length")]:
            client.complete.reset_mock()
            client.complete.return_value = Completion(
                body["request_id"], body["model"], dict(role="assistant", content="12"),
                finish, dict(prompt_tokens=n, completion_tokens=1, total_tokens=n+1))
            if n == 415 and finish == "stop":
                self.assertFalse(query.query(client, body)["automatic_retry"])
            else:
                with self.assertRaises(ProtocolError):
                    query.query(client, body)
            client.complete.assert_called_once_with(body)

    def test_video_checks_and_explicit_worker(self):
        with patch.object(media.subprocess, "run") as run:
            for values in ({"frames": 1}, {"frames": 33}, {"frames": True},
                           {"timeout": float("nan")}, {"timeout": 61}, {"backend": "auto"}):
                with self.assertRaises(ValueError):
                    media.sample_video(self.image, **values)
            run.assert_not_called()
            run.side_effect = subprocess.TimeoutExpired("decoder", 30)
            with self.assertRaises(subprocess.TimeoutExpired):
                query.build_request("Describe", video=self.image)
            run.assert_called_once()
            args = run.call_args.args[0]
            self.assertEqual(args[1], "-IB")
            self.assertEqual(args[args.index("--backend")+1], "cpu")
            self.assertEqual(run.call_args.kwargs["timeout"], 30)
        self.image.write_bytes(b"not a supported image")
        with self.assertRaises(ValueError):
            media.image_part(self.image)
