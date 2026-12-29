"""Verify historical failures separately from the ordered Thor candidate."""

import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
MODEL = "qwen4-35b-a3b"
IDS = [760, 6511, 314, 9338, 369]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(name):
    return json.loads((HERE / name).read_bytes())


def metric(x, limit):
    require(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= limit,
            "invalid or excessive relative L2")


def local(data, *, historical=True):
    require(data["ids"] == IDS and data["greedy"] == [11751, 13], "prompt or tokens")
    require(len(data["head_l2"]) == 2 and len(data["layers"]) == 40, "coverage")
    for v in data["head_l2"]:
        metric(v, .01)
    for i, row in enumerate(data["layers"]):
        require(row["layer"] == i and ("ple" in row) == (i == 1), "layer layout")
        keys = {"trunk", "attention", "moe", "mix", "mix_moe", "combine"}
        if i == 1:
            keys.add("ple")
        for k in keys:
            for phase in ("prefill", "decode"):
                metric(row[k][phase], .05 if k == "trunk" else .01)
        if not historical or i != 15:
            require(row["rounding"] == [], "unexpected routing difference")
        else:
            diff, = row["rounding"]
            require(diff["row"] == 4 and diff["expert"] == 38 and
                    diff["cpu"] == -4.375 and diff["actual"] == -4.34375 and
                    diff["midpoint"] == -4.359375 and
                    0 < diff["midpoint"] - diff["exact"] <= 1e-5 * abs(diff["exact"]),
                    "router boundary")


def unconditional(data, *, historical=True):
    require(data["ids"] == IDS and data["first"] == data["native_first"] == 11751
            and data["second"] == data["native_second"] == 13, "greedy reference")
    require([v["layer"] for v in data["layers"]] == list(range(40)), "layer count")
    for v in data["layers"]:
        metric(v["local_l2"], .05)
        metric(v["chain_l2"], math.inf)
    metric(data["head_l2"], .01)
    for field in ("logits_l2", "decode_l2"):
        metric(data[field], math.inf if historical else .15)
        if historical:
            require(data[field] > .15, "lost original failed comparison")


def response(request, body, index):
    require(request["model"] == MODEL and request["temperature"] == 0 and
            request["enable_thinking"] is False and request["max_tokens"] == 24 and
            request["stream"] is (index == 1), "Chat controls")
    prompt = ("中国的首都是哪个城市？只输出城市名。" if index == 1
              else "What is 21 + 21? Reply with just the number.")
    require(request["messages"] == [{"role": "user", "content": prompt}], "request")
    if index != 1:
        data = json.loads(body)
        choice, = data["choices"]
        usage = data["usage"]
        require(data["model"] == MODEL and choice["finish_reason"] == "stop" and
                choice["message"]["content"] == "42" and
                usage["prompt_tokens"] + usage["completion_tokens"] ==
                usage["total_tokens"] and usage["completion_tokens"] > 0, "JSON")
        return
    require(stream(body)[0] == "北京", "SSE content")


def stream(body):
    events = [s for s in body.splitlines() if s]
    require(all(s.startswith("data: ") for s in events) and
            events[-1] == "data: [DONE]" and events.count("data: [DONE]") == 1, "SSE")
    rows = [json.loads(s[6:]) for s in events[:-1]]
    require(len({r["id"] for r in rows}) == 1 and
            all(r["model"] == MODEL and len(r["choices"]) == 1 for r in rows), "SSE identity")
    choices = [r["choices"][0] for r in rows]
    require([c["finish_reason"] for c in choices if c["finish_reason"]] == ["stop"]
            and choices[-1]["finish_reason"] == "stop", "SSE end")
    return "".join(c["delta"].get("content") or "" for c in choices), len(rows)


def memory(obs):
    reserved, started, released = obs["reservation"]
    for item, event in zip((reserved, started, released),
                           ("prepared", "startup_complete", "finalized")):
        require(item["event"] == event and item["status"] == "PASS" and
                item["allocated"] == item["count"] == 1289 and
                item["device_bytes"] == 24215902480 and
                item["release_unknown"] == 0 and
                item["plan_sha256"] == reserved["plan_sha256"], "allocation plan")
    require(started["handed_live"] == released["consumed"] == released["freed"] == 1289
            and released["handed_live"] == released["unhanded_remaining"] == 0, "release")
    q = obs["quota"]
    require(q["event"] == "server_destroyed" and q["enabled"] is True
            and q["poisoned"] is False and q["peak_bytes"] >= released["device_bytes"]
            and all(q[k] == 0 for k in ("entries", "live_bytes", "pending_bytes",
                                        "unknown_bytes", "charged_bytes",
                                        "contract_failures", "backend_failures")), "quota")


def lease(data, command, failed=False):
    nvml = data["nvml_session"]
    require(data["command"][3:] == command and data["compute_backend"] == "nvml" and
            data["performance_acceptance"] is False and nvml["status"] == "OK" and
            nvml["completed_queries"] == nvml["queries"] > 0 and
            nvml["worker_reaped"] is True and nvml["worker_returncode"] == 0 and
            data["status"] == ("COMMAND_FAILED" if failed else "COMPLETED") and
            data["child_returncode"] == int(failed), "GPU lease")


def identities(obs):
    assets = obs["assets"]
    require(set(assets) == {"l2a", "diag_tc", "breakdown", "http1", "replay1"},
            "missing stage")
    keys = {"q4t", "q4t_text_capture", "l2.py", "qwen4_text_reference.py"}
    for row in assets.values():
        require(set(row) == keys and
                all(re.fullmatch("[a-f0-9]{64}", v) for v in row.values()), "asset identity")
    require(len({row["q4t"] for row in assets.values()}) == 1, "changed engine")
    require(assets["l2a"] == assets["breakdown"] and
            assets["http1"] == assets["diag_tc"] and
            assets["l2a"]["q4t_text_capture"] == assets["http1"]["q4t_text_capture"]
            and assets["replay1"]["q4t_text_capture"] != assets["l2a"]["q4t_text_capture"],
            "capture identity")
    ref = "qwen4_text_reference.py"
    require(assets["l2a"][ref] != assets["replay1"][ref] == assets["http1"][ref]
            and re.fullmatch("[a-f0-9]{64}", obs["capture_reference"])
            and re.fullmatch("[a-f0-9]{64}", obs["offline_reference"]), "reference identity")
    require(len(obs["direct_layers"]) == 40 and
            all(re.fullmatch("[a-f0-9]{64}", v) for v in obs["captures"].values()),
            "capture digests")


def execution(obs, *, ordered=False):
    prefix = "ordered_projection=pass cases=3\n" if ordered else ""
    require([m["id"] for m in obs["models"]["data"]] == [MODEL], "model")
    require(obs["direct"] == obs["flash"] == " Paris." and obs["server_exit"] == 0
            and obs["replay"].strip() == prefix +
            "layers=40 slots=2 first=11751 second=13 decode_equal=1" and
            obs["captures"]["decode.bf16"] == obs["captures"]["replay.bf16"]
            and obs["captures"]["layer-39.bf16"] == obs["captures"]["full.bf16"]
            and all(obs["captures"][f"layer-{i}.bf16"] == obs["direct_layers"][i]
                    for i in range(40)), "direct or slot replay")
    require(len(obs["requests"]) == len(obs["responses"]) == 3, "Chat count")
    for i in range(3):
        response(obs["requests"][i], obs["responses"][i], i)


def tool_round(calls, *, failed):
    expected = (["The exact version string from the tool is:\n\n**v0.1.0**"]
                if failed else ["v0.1.0", "v7.8.9"])
    require(len(calls) == 1 + len(expected), "tool round count")
    first, *results = calls
    req = first["request"]
    tool, = req["tools"]
    user, = req["messages"]
    require(req["model"] == MODEL and req["stream"] is False and
            req["enable_thinking"] is False and req["temperature"] == 0 and
            req["parallel_tool_calls"] is False and tool["type"] == "function" and
            tool["function"]["name"] == "read_release" and
            tool["function"]["strict"] is True and
            req["tool_choice"] == dict(type="function", function=dict(name="read_release"))
            and user["role"] == "user", "named tool")
    for call in calls:
        require(call["http_status"] == 200 and call["reasoning_chars"] == 0 and
                hashlib.sha256(call["response"].encode()).hexdigest() ==
                call["response_sha256"], "tool response digest")
    body = json.loads(first["response"])
    choice, = body["choices"]
    msg = first["message"]
    action, = msg["tool_calls"]
    require(body["model"] == MODEL and msg == choice["message"] and
            first["finish_reason"] == choice["finish_reason"] == "tool_calls" and
            action["type"] == "function" and action["id"] and
            action["function"]["name"] == "read_release" and
            json.loads(action["function"]["arguments"]) == {"project": "q4t"},
            "tool arguments")
    for i, (record, want) in enumerate(zip(results, expected)):
        version = "v7.8.9" if i else "v0.1.0"
        result = dict(role="tool", tool_call_id=action["id"],
                      content=json.dumps(dict(version=version)))
        require(record["request"] == dict(req, messages=[user, msg, result],
                                           tool_choice="none", stream=True), "tool return")
        text, count = stream(record["response"])
        require(text == record["message"]["content"] == want and
                record["finish_reason"] == "stop" and record["done"] == 1 and
                record["events"] == count, "tool answer")


def ordered_identity(obs, old, *, retry):
    driver, source, engine = (
        ("tool-return.py", "00dba9eac327baa02d36509fd2cdfc00857c3bc0",
         "f15cfd03d6de2aa2416a711daa06ae34e90e1628568fc861706c754ee712b589")
        if retry else
        ("ordered.py", "698ef3bad3f137b5070e548aef777d011fe8ded7",
         "3645ddfb951152b87a47643a3c383e430b4527e33440e5058a77b532cc9399b3"))
    require(obs["source"] == source and all(obs[k] == old[k] for k in
            ("model", "revision", "nvidia_metadata_only", "shards")) and
            obs["pinned_tools"] == "99ef3c296bd7eaa4c0bf9dca8fe403ccb7a818d2" and
            obs["version_file"] == dict(name="README.md", sha256=
                "e9de921b0fca2685944542d68f82d61e61086a5379c516f8e3cafe8892fcd881"),
            "ordered source")
    ref = "qwen4_text_reference.py"
    assets = dict(q4t=engine, q4t_text_capture=
                  "d30fd3af7bd204b18ec962ac02cc9b220e362ee616fb4d79ac0650dd368c6426")
    assets[ref] = old["assets"]["replay1"][ref]
    assets[driver] = ("7c1344501c5f54befd89e7d218d04483929a9cadf07ca03b6c7921d159f8bfbb"
                      if retry else
                      "f002211a46310a299a879929243b8e2a6c168d588550b1b07f43b7cb170a6c60")
    if not retry:
        assets["qwen4_text_boundaries.py"] = old["offline_reference"]
    require(obs["assets"] == assets, "ordered binaries and reference")
    require(obs["server_exit"] == 0 and [m["id"] for m in obs["models"]["data"]] == [MODEL],
            "Chat server")
    memory(obs)


def same_capture(ref, boundaries):
    require(ref["head_l2"] == boundaries["head_l2"][0] and
            [x["local_l2"] for x in ref["layers"]] ==
            [x["trunk"]["prefill"] for x in boundaries["layers"]],
            "different captures")


def verify_ordered(old):
    lease(load("dense-only-lease.json"), ["order1"], failed=True)
    lease(load("ordered-pilot-lease.json"), ["order2"])
    lease(load("ordered-lease.json"), ["ordered1"], failed=True)
    lease(load("tool-return-lease.json"), ["tool-return1"])
    pilot = load("dense-only.json")
    metric(pilot["logits_l2"], .15)
    metric(pilot["decode_l2"], math.inf)
    require(pilot["decode_l2"] > .15, "lost projection-only failure")
    obs = load("ordered.json")
    retry = load("tool-return.json")
    ordered_identity(obs, old, retry=False)
    ordered_identity(retry, old, retry=True)
    require(obs["failed_checks"] == ["tool_result_exact_text"] and
            obs["unconditional_passed"] is True, "mistaken stage result")
    ref = load("ordered-ref.json")
    boundaries = load("ordered-boundaries.json")
    unconditional(ref, historical=False)
    local(boundaries, historical=False)
    same_capture(ref, boundaries)
    names = {"ids.txt", "logits.bf16", "decode.bf16", "full.bf16", "replay.bf16"}
    names.update(f"layer-{i}.bf16" for i in range(40))
    require(set(obs["captures"]) == names and len(obs["direct_layers"]) == 40 and
            all(re.fullmatch("[a-f0-9]{64}", v) for v in obs["captures"].values()),
            "ordered capture digests")
    execution(obs, ordered=True)
    prior = load("protocol.json")["calls"]
    require(len(obs["calls"]) == 5 and obs["calls"][3]["request"] ==
            retry["calls"][0]["request"] == prior[3]["request"], "tool request drift")
    for i, call in enumerate(obs["calls"][:3]):
        require(call["request"] == prior[i]["request"] and call["http_status"] == 200
                and call["finish_reason"] == "stop" and call["message"]["content"] == "42"
                and (call["reasoning_chars"] > 0 if i else call["reasoning_chars"] == 0)
                and re.fullmatch("[a-f0-9]{64}", call["response_sha256"]), "thinking")
    require(obs["calls"][0]["usage"]["q4t_thinking_budget"] ==
            dict(limit=0, consumed=0, forced_closure_tokens=1) and
            obs["calls"][2]["done"] == 1 and obs["calls"][2]["events"] > 0, "budget")
    tool_round(obs["calls"][3:], failed=True)
    tool_round(retry["calls"], failed=False)
    for name, count in (("ordered", 60), ("tool-return", 61)):
        log = (HERE / f"{name}-cpu.txt").read_text().splitlines()
        require(log[-1] == f"{count} tests, {count} passed, 0 failed, 0 skipped" and
                len(set(log[:-1])) == count and
                all(line.startswith("[PASS] ") for line in log[:-1]), "ordered CPU")


def verify():
    for args in (["l2a", "capture", "direct", "chat", "flash"],
                 ["diag_tc", "tc"], ["breakdown", "direct"],
                 ["http1", "chat", "flash"], ["replay1", "replay"]):
        lease(load(args[0] + "-lease.json"), args, args[0] in ("l2a", "diag_tc"))
    obs = load("observations.json")
    require(obs["model"] == "RadixArk/Qwen4-35B-A3B-NVFP4" and
            obs["revision"] == "b5e5f103d0413640b83981af5b9cb932fd0e6d53" and
            obs["nvidia_metadata_only"] == "00b1f612ea8c24739c2fc38d010d92ce54349e22"
            and len(obs["shards"]) == 11 and
            all(re.fullmatch("[a-f0-9]{64}", v) for v in obs["shards"].values()),
            "model identity")
    require(len(obs["rebuilt_nvidia"]) == 4 and
            [v["local_reordered"] == v["official"]
             for _, v in sorted(obs["rebuilt_nvidia"].items())] == [True, False, False, False],
            "different payloads")
    identities(obs)
    execution(obs)
    memory(obs)
    local(load("boundaries.json"))
    for key in ("initial", "rounded", "double", "cuda_dense"):
        unconditional(load(key + ".json"))
    require(obs["unconditional_passed"] is False, "unresolved drift")
    plans = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
             for line in (HERE / "plans.txt").read_text().splitlines()]
    require(len(plans) == 7 and [p["shards"] for p in plans] == [11]*5+[4, 11]
            and [p["planned_device"] for p in plans] == [
                24215902480, 24951396624, 27473090832, 30835349776,
                28041816372, 24215902480, 78406002448], "memory estimates")
    for p in plans[:-1]:
        n = p["seq"] * p["len"]
        require(p["metadata_only"] == 1 and p["mtp"] == 0 and p["layers"] == 40
                and p["kv"] == 20480 * n and p["index"] == 5120 * n and
                p["tensors"] == 124267 and p["indexed_bytes"] == 46861194748,
                "metadata plan")
    require((HERE / "cpu.txt").read_text().splitlines()[-1] ==
            "56 tests, 56 passed, 0 failed, 0 skipped", "CPU contracts")
    errors = (HERE / "negative.txt").read_text().splitlines()
    require(len(errors) == 12 and len({s.split()[0] for s in errors}) == 12 and
            all(" 1 text plan: " in s for s in errors), "negative contracts")
    verify_ordered(obs)
    print("Verified original failures and bounded two-step Qwen4-35B pass.")


if __name__ == "__main__":
    verify()
