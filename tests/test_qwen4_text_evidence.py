"""Exercise the recorded-result verifier without importing numerical tools."""

import hashlib
import json
from pathlib import Path
import runpy
import unittest

VERIFY = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                            "engine/docs/evidence/qwen4-35b-20261229/verify.py"))


def layer(i):
    keys = ["trunk", "moe", "attention", "mix", "mix_moe", "combine"]
    if i == 1:
        keys.append("ple")
    row = {k: dict(prefill=.0002, decode=.0003) for k in keys}
    row.update(layer=i, rounding=[])
    if i == 15:
        row["rounding"].append(dict(expert=38, row=4, exact=-4.359380475303624,
                                    midpoint=-4.359375, cpu=-4.375, actual=-4.34375))
    return row


class RecordedResults(unittest.TestCase):
    def test_every_checked_stage_required(self):
        row = {"q4t": "1"*64, "l2.py": "2"*64, "q4t_text_capture": "3"*64,
               "qwen4_text_reference.py": "4"*64}
        later = {**row, "qwen4_text_reference.py": "5"*64}
        replay = {**later, "q4t_text_capture": "6"*64}
        stages = dict(l2a=row, breakdown=row, http1=later, diag_tc=later, replay1=replay)
        data = dict(assets=stages, capture_reference="7"*64, offline_reference="8"*64,
                    captures={"logits": "9"*64}, direct_layers=["9"*64]*40)
        VERIFY["identities"](data)
        for k in stages:
            with self.assertRaises(ValueError):
                VERIFY["identities"](dict(data, assets={s: v for s, v in stages.items() if s != k}))
        for key in replay:
            changed = {**replay, key: "invalid"}
            with self.assertRaises(ValueError):
                VERIFY["identities"](dict(data, assets=dict(stages, replay1=changed)))

    def test_all_boundaries_required(self):
        data = dict(ids=VERIFY["IDS"], head_l2=[.0002, .0002], greedy=[11751, 13],
                    layers=[layer(i) for i in range(40)])
        VERIFY["local"](data)
        for target, key, value in (
                (data["layers"][1]["ple"], "prefill", .02),
                (data["layers"][23]["trunk"], "decode", .051),
                (data["layers"][0]["moe"], "decode", float("nan")),
                (data["layers"][15]["rounding"][0], "exact", -4.36),
                (data["layers"][39], "layer", 38),
                (data, "greedy", [11751, 11])):
            old = target[key]
            target[key] = value
            with self.assertRaises(ValueError):
                VERIFY["local"](data)
            target[key] = old

    def test_stream_missing_terminator_or_wrong_content(self):
        request = dict(messages=[dict(role="user", content="中国的首都是哪个城市？只输出城市名。")],
                       model=VERIFY["MODEL"], stream=True, max_tokens=24,
                       temperature=0, enable_thinking=False)
        body = ('data: {"model":"qwen4-35b-a3b","id":"1","choices":'
                '[{"delta":{"content":"北京"},"finish_reason":"stop"}]}\n\n'
                'data: [DONE]\n\n')
        VERIFY["response"](request, body, 1)
        for altered in (body.replace("北京", "42"), body.replace("stop", "length"),
                        body.replace("[DONE]", ""), body + 'data: [DONE]\n'):
            with self.assertRaises(ValueError):
                VERIFY["response"](request, altered, 1)

    def test_unconditional_failure_must_remain_visible(self):
        row = dict(ids=VERIFY["IDS"], layers=[dict(layer=i, local_l2=.01, chain_l2=.09)
                                             for i in range(40)], head_l2=.001,
                   first=11751, native_first=11751, second=13, native_second=13,
                   logits_l2=.16, decode_l2=.19)
        VERIFY["unconditional"](row)
        with self.assertRaises(ValueError):
            VERIFY["unconditional"](dict(row, decode_l2=0.))
        with self.assertRaises(ValueError):
            VERIFY["unconditional"](dict(row, logits_l2=float("nan")))

    def test_ordered_requires_both_steps_and_all_layers(self):
        row = dict(ids=VERIFY["IDS"], layers=[dict(layer=i, local_l2=.01, chain_l2=.09)
                                             for i in range(40)], head_l2=.001,
                   first=11751, native_first=11751, second=13, native_second=13,
                   logits_l2=.15, decode_l2=.15)
        VERIFY["unconditional"](row, historical=False)
        for key, value in (("logits_l2", .15001), ("decode_l2", .15001),
                           ("logits_l2", float("inf")), ("decode_l2", float("nan")),
                           ("native_second", 19), ("layers", row["layers"][:-1])):
            with self.assertRaises(ValueError):
                VERIFY["unconditional"]({**row, key: value}, historical=False)
        layers = [layer(i) for i in range(40)]
        data = dict(ids=VERIFY["IDS"], head_l2=[.001, .001], greedy=[11751, 13],
                    layers=layers)
        with self.assertRaises(ValueError):
            VERIFY["local"](data, historical=False)
        layers[15]["rounding"].clear()
        VERIFY["local"](data, historical=False)
        with self.assertRaises(ValueError):
            VERIFY["local"](data)

    def test_tool_output_must_be_bound_to_call_and_result(self):
        msg = dict(role="assistant", content=None, tool_calls=[
            dict(id="A", type="function", function=dict(name="read_release",
                 arguments='{"project":"q4t"}'))])
        user = dict(role="user", content="Read version")
        req = dict(model=VERIFY["MODEL"], stream=False, enable_thinking=False,
                   temperature=0, parallel_tool_calls=False, messages=[user],
                   tools=[dict(type="function", function=dict(name="read_release", strict=True))],
                   tool_choice=dict(type="function", function=dict(name="read_release")))

        def record(req, message, stop, body, **extra):
            return dict(request=req, http_status=200, message=message, finish_reason=stop,
                        reasoning_chars=0, response=body, **extra,
                        response_sha256=hashlib.sha256(body.encode()).hexdigest())

        def reply(version, answer, call_id="A"):
            result = dict(role="tool", tool_call_id=call_id,
                          content=json.dumps(dict(version=version)))
            request = dict(req, stream=True, messages=[user, msg, result], tool_choice="none")
            item = dict(delta=dict(content=answer), finish_reason="stop")
            chunk = dict(model=VERIFY["MODEL"], id="1", choices=[item])
            return record(request, item["delta"], "stop",
                          f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n", done=1, events=1)

        body = dict(model=VERIFY["MODEL"], choices=[dict(message=msg, finish_reason="tool_calls")])
        call = record(req, msg, "tool_calls", json.dumps(body))
        original = reply("v0.1.0", "v0.1.0")
        control = reply("v7.8.9", "v7.8.9")
        VERIFY["tool_round"]([call, original, control], failed=False)
        for item in (reply("v7.8.9", "v0.1.0"), reply("v7.8.9", "v7.8.9", "B"),
                     reply("v0.1.0", "v7.8.9"), reply("v7.8.9", "**v7.8.9**"),
                     dict(control, response=original["response"])):
            with self.assertRaises(ValueError):
                VERIFY["tool_round"]([call, original, item], failed=False)

    def test_unrelated_locally_passing_captures_do_not_pair(self):
        report = dict(head_l2=.001, layers=[dict(local_l2=.0002) for _ in range(40)])
        boundaries = dict(head_l2=[.001, .001], layers=[layer(i) for i in range(40)])
        VERIFY["same_capture"](report, boundaries)
        boundaries["layers"][32]["trunk"]["prefill"] = .0003
        with self.assertRaisesRegex(ValueError, "different captures"):
            VERIFY["same_capture"](report, boundaries)
