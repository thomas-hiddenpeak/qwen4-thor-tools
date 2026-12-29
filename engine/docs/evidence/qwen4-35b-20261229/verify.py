"""Replay bounded Thor text observations. Unconditional logit drift stays open."""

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


def local(data):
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
        if i != 15:
            require(row["rounding"] == [], "unexpected routing difference")
        else:
            diff, = row["rounding"]
            require(diff["row"] == 4 and diff["expert"] == 38 and
                    diff["cpu"] == -4.375 and diff["actual"] == -4.34375 and
                    diff["midpoint"] == -4.359375 and
                    0 < diff["midpoint"] - diff["exact"] <= 1e-5 * abs(diff["exact"]),
                    "router boundary")


def unconditional(data):
    require(data["ids"] == IDS and data["first"] == data["native_first"] == 11751
            and data["second"] == data["native_second"] == 13, "greedy reference")
    require([v["layer"] for v in data["layers"]] == list(range(40)), "layer count")
    for v in data["layers"]:
        metric(v["local_l2"], .05)
        metric(v["chain_l2"], math.inf)
    metric(data["head_l2"], .01)
    for field in ("logits_l2", "decode_l2"):
        metric(data[field], math.inf)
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
    events = [s for s in body.splitlines() if s]
    require(all(s.startswith("data: ") for s in events) and
            events[-1] == "data: [DONE]" and events.count("data: [DONE]") == 1, "SSE")
    rows = [json.loads(s[6:]) for s in events[:-1]]
    require(len({r["id"] for r in rows}) == 1 and
            all(r["model"] == MODEL and len(r["choices"]) == 1 for r in rows), "SSE identity")
    choices = [r["choices"][0] for r in rows]
    require("".join(c["delta"].get("content") or "" for c in choices) == "北京" and
            [c["finish_reason"] for c in choices if c["finish_reason"]] == ["stop"]
            and choices[-1]["finish_reason"] == "stop", "SSE content or end")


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
    require([m["id"] for m in obs["models"]["data"]] == [MODEL], "model")
    require(obs["direct"] == obs["flash"] == " Paris." and obs["server_exit"] == 0
            and obs["replay"].strip() ==
            "layers=40 slots=2 first=11751 second=13 decode_equal=1" and
            obs["captures"]["decode.bf16"] == obs["captures"]["replay.bf16"]
            and obs["captures"]["layer-39.bf16"] == obs["captures"]["full.bf16"]
            and all(obs["captures"][f"layer-{i}.bf16"] == obs["direct_layers"][i]
                    for i in range(40)), "direct or slot replay")
    require(len(obs["requests"]) == len(obs["responses"]) == 3, "Chat count")
    for i in range(3):
        response(obs["requests"][i], obs["responses"][i], i)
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
    print("Verified bounded Qwen4-35B observations. Unconditional logits gate FAILED.")


if __name__ == "__main__":
    verify()
