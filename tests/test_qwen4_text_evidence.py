"""Exercise the recorded-result verifier without importing numerical tools."""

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
