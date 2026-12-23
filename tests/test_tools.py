import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gdn_chunked_ref as gdn
import loadtest
import mrope_ref


class ToolTests(unittest.TestCase):
    def test_mrope_reference(self):
        rows, delta, logical = mrope_ref.compute_mrope([4, 3, 2], [(1, 4, 4), (2, 4, 4)])
        self.assertEqual(delta, -8)
        np.testing.assert_array_equal(logical, np.arange(21))
        np.testing.assert_array_equal(rows, [
            [0,1,2,3,4,4,4,4,6,7,8,9,9,9,9,10,10,10,10,11,12],
            [0,1,2,3,4,4,5,5,6,7,8,9,9,10,10,9,9,10,10,11,12],
            [0,1,2,3,4,5,4,5,6,7,8,9,10,9,10,9,10,9,10,11,12],
        ])

    def test_mrope_invalid(self):
        for runs, grids in [([0], []), ([1], [(1,2,2)]), ([0,0], [(1,3,4)]), ([-1], [])]:
            with self.assertRaises(ValueError):
                mrope_ref.compute_mrope(runs, grids)

    def test_chunked_and_short_final_chunk(self):
        for size in [1, 7, 8, 40]:
            with patch.object(gdn, "C", size):
                for a, b in zip(gdn.golden(), gdn.chunked()):
                    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_workload(self):
        with patch.object(loadtest.http.client, "HTTPConnection") as connect:
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "choices": [{"message": {"role": "assistant", "content": "Hi"},
                             "finish_reason": "stop"}], "usage": {"completion_tokens": 8}
            }).encode()
            self.assertEqual(loadtest.one_request(9876, "hello", 8)[0], 8)
            connect.assert_called_once_with("127.0.0.1", 9876, timeout=1200)
            self.assertEqual(json.loads(conn.request.call_args.args[2])["model"], "qwen3.8-flash-next")
            conn.close.assert_called_once()

    def test_invalid_completion(self):
        for choices in [[{}], "failed", [], [{"message": {"role": "assistant", "content": "x"}}],
                        [{"finish_reason": "stop", "message": {"role": "user", "content": "x"}}]]:
            with patch.object(loadtest.http.client, "HTTPConnection") as connect:
                reply = connect.return_value.getresponse.return_value
                reply.status = 200
                reply.read.return_value = json.dumps({
                    "choices": choices, "usage": {"completion_tokens": 8}}).encode()
                with self.assertRaises(ValueError):
                    loadtest.one_request(8000, "hello", 8)

    def test_error_is_not_retried(self):
        for code in [200, 302, 429, 503]:
            with patch.object(loadtest.http.client, "HTTPConnection") as connect:
                conn = connect.return_value
                conn.getresponse.return_value.status = code
                conn.getresponse.return_value.read.return_value = b'{}'
                with self.assertRaises(ValueError):
                    loadtest.one_request(8000, "hello", 8)
                conn.request.assert_called_once()
                conn.close.assert_called_once()

    def test_cli(self):
        for name, marker in [("mrope_ref", "delta=-8"), ("gdn_chunked_ref", "max abs diff"),
                             ("roofline_prefill", "Historical")]:
            out = subprocess.check_output([sys.executable, "-IB", ROOT / "tools" / (name + ".py")])
            self.assertIn(marker, out.decode())

    def test_guides(self):
        commands = [re.findall(r"```sh\n(.*?)```", (ROOT / p).read_text(), re.S)
                    for p in ["README.md", "README.zh-CN.md"]]
        self.assertTrue(commands[0])
        self.assertEqual(*commands)
