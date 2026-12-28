"""Replay public, redacted observations. Never opens a device or grants authority."""
from pathlib import Path
import hashlib
import json
import re
import sys

if not __debug__:
    raise SystemExit("Checks require assertions")

HERE = Path(__file__).resolve().parent
ROLES = ("primary", "fallback")
PROFILES = ("primary", "light")
START = dict(primary=115529546726, light=108980554094)
GATE = dict(primary=121319879596, light=114770886964)
EXPECTED = {(role, profile) for role in ROLES for profile in PROFILES}
CONTENT = dict(format="q4t-model-content-v1", files=23,
               sha256="f8d37fc012c01aeab524aa36ac0e728b926ec6a6213f3253002cc52c7659f1f6")


def read(name):
    return json.loads((HERE / name).read_bytes())


def sha(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def valid(value):
    assert re.fullmatch("[0-9a-f]{64}", value) and len(set(value)) > 1
    return value


def lease(row):
    assert row["status"] == "COMPLETED" and row["compute_backend"] == "nvml"
    assert row["child_returncode"] == 0 and row["lease_inherited_by_child"]
    assert row["released"] and row["performance_acceptance"] is False
    session = row["nvml_session"]
    assert session["status"] == "OK" and session["worker_reaped"]
    assert session["queries"] == session["completed_queries"] > 0
    assert session["worker_returncode"] == 0
    for key in ("exit.json", "nvml-queries.jsonl"):
        valid(row["sha256"][key])


def memory(row, profile):
    assert row["state"] == "admitted"
    assert row["headroom_bytes"] == 2048 * 2**20
    assert row["estimate_bytes"] + row["headroom_bytes"] == row["required_bytes"] == START[profile]
    assert row["observed_total_bytes"] >= row["observed_available_bytes"] >= START[profile]


def quota(row):
    assert row["enabled"] and row["event"] == "server_destroyed" and not row["poisoned"]
    assert row["scope"] == "process_requested_cuda_bytes" and row["physical_ram_limit"] is False
    assert 0 < row["peak_bytes"] <= row["limit_bytes"] == 118728574156
    for key in ("entries", "live_bytes", "pending_bytes", "unknown_bytes", "charged_bytes",
                "byte_rejections", "entry_rejections", "stream_rejections",
                "contract_failures", "backend_failures"):
        assert type(row[key]) is int and row[key] == 0


def groups(rows):
    assert len(rows) == 4
    result = {(r["role"], r["profile"]): r for r in rows}
    assert result.keys() == EXPECTED
    return result


def capacity(proof, review, host):
    budget = read("budget.json")
    assert budget["required"] == START
    assert budget["groups"]["main"] + budget["delta"] == budget["legacy_total"] == 83995036096
    assert budget["delta"] == 5253461958
    assert proof["content"] == CONTENT and proof["lease_sha256"] == sha("lease.json")
    assert valid(proof["original_sha256"]) == review["capacity_sha256"]
    assert proof["model_record_sha256"] == valid(review["qualification_model_sha256"])
    assert not proof["deployment_authorized"] and not proof["business_qualified"]
    lease(read("lease.json"))
    for (role, profile), row in groups(proof["rows"]).items():
        assert row["engine"] == review["images"][role]["engine_sha256"]
        assert row["status"] == "PASS" and row["starts"] == 1 and row["model_exit"] == 0
        assert row["ports_free"] and row["registered_unchanged"]
        assert row["qualification_model_sha256"] == valid(host["trial_model_sha256"])
        assert row["mtp_enabled"] == (profile == "primary")
        assert (row["http_calls"], row["model_requests"]) == (
            (21, 5) if profile == "primary" else (5, 2))
        if profile == "primary":
            assert row["foreign"] == 404 and row["delegated_generations"] == 1
            valid(row["shell_sha256"])
        else:
            assert row["shell_sha256"] is None
        for field in ("customer_sha256", "wire_sha256"):
            valid(row[field])
        memory(row["before_allocations"], profile)
        quota(row["quota"])


def trials(group, name, trial_sha):
    lease(group["lease"])
    pids = {r["pid"] for r in group["rows"]}
    assert len(pids) == 4 and all(type(pid) is int and pid > 1 for pid in pids)
    for (_, profile), row in groups(group["rows"]).items():
        assert row["files"]["qualification-model.json"] == trial_sha
        assert row["threshold"] == GATE[profile]
        times = row["sample_offsets_us"]
        assert len(row["available"]) == len(times) == 4
        assert all(b - a >= 1000000 for a, b in zip(times, times[1:]))
        assert min(row["available"]) >= GATE[profile]
        checks = row["memory"]["checks"]
        assert checks["before_metadata"]["state"] == checks["before_ready"]["state"] == "admitted"
        memory(checks["before_allocations"], profile)
        assert row["memory"]["failure_policy"] == "stop_startup"
        assert row["memory"]["headroom_mib"]["effective"] == 2048
        quota(row["quota"])
        counts = row["counts"]
        assert counts["starts"] == counts["ingress_starts"] == 1
        if name == "live":
            assert counts["sdk_posts"] == counts["chats"] == 1
            assert row["media_created"] == 201 and row["returned_chat"] == "42"
            assert row["session_closed"] and row["other"] == 404
            assert row["conversation"] == ("created" if profile == "primary" else "recovered")
            assert row["terminal"] == ["response.failed"] and row["error_code"] == "server_error"
            assert row["cause"] == "background_execution_interrupted"
        else:
            assert row["https"] == 5 and counts["chats"] == 3
            assert counts["embeddings"] == counts["videos"] == 1
            assert row["schema"] == 42 and row["media"] == ["red", "blue"] and row["embedding"] == 32
            assert row["tool_digest"] == "2265eb26d4cbfd2a5fe87b86afdeae5276555299cafad0c6f60bae240f82dbdb"


def preflight():
    review, source, binding, host = map(read, ("review.json", "source.json", "binding.json", "host.json"))
    assert host["arch"] == "aarch64" and "Thor" in host["model"]
    assert host["registered_before"] == 798 and not host["deployment_authorized"]
    assert host["plan"]["revision"] == 798 and host["plan"]["version_revision"] == 328
    assert host["plan"]["desired"] == "STOPPED" and not host["plan"]["model_actions"]
    assert not host["plan"]["archived"] and len(host["plan"]["entries"]) == 3
    valid(host["plan"]["plan_sha256"])
    assert all(x["status"] == "ENV_ABORT" and x["worker_reaped"] for x in host["aborts"])
    assert [x["completed_queries"] for x in host["aborts"][:3]] == [163, 48, 50]
    assert host["issuer_negatives"] == 10 and host["pair_negatives"] == 47
    assert host["reverse_checked"] and host["inputs_unchanged"]
    assert review["format"] == "q4t-native-business-review-v2" and not review["deployment_authorized"]
    assert len(set(review["retained"])) == 16 and review["sources"] == source["roles"]
    assert len(source["plan"]["retained_fallback_inputs"]) == 3
    assert source["plan"]["inputs"] == 1215
    assert review["control_binding_sha256"] == sha("binding.json")
    assert binding["measured"]["live_worker_files"] == binding["delivered"]["live_worker_files"]
    assert review["live"]["lease"]["sha256"]["exit.json"] != review["application"]["lease"]["sha256"]["exit.json"]
    assert binding["qualified_engine_only"] and review["images"] == binding["delivered"]
    assert len({valid(review["images"][r]["engine_sha256"]) for r in ROLES}) == 2
    assert len({source["roles"][r]["source"] for r in ROLES}) == 2
    for role in ROLES:
        src = source["roles"][role]
        assert src["base"] == "cf86e44ed0f5cb18f231a70fd17738021595849a"
        assert src["files"] == 3023 and re.fullmatch("[a-f0-9]{40}", src["source"])
        for key in ("tree_sha256", "bundle_sha256", "incremental_sha256"):
            valid(src[key])
        assert review["images"][role]["engine_sha256"] == binding["measured"][role]["engine_sha256"]
        assert set(binding["changed"][role]) == {"bin/q4t", "bin/q4t-guardian", "bin/q4t-resource-enter"}
    capacity(read("capacity.json"), review, host)
    for name in ("live", "application"):
        trials(review[name], name, host["trial_model_sha256"])
    return review


def managed(review):
    candidate = read("candidate.json")
    assert candidate["format"] == "q4t-native-service-candidates-v1"
    assert valid(candidate["primary"]["manifest_sha256"]) != valid(candidate["fallback"]["manifest_sha256"])
    dispatcher = valid(read("host.json")["control"]["files"]["q4t"]["sha256"])
    assert not any(candidate[k] for k in ("deployment_authorized", "model_actions",
                                           "managed_service_accepted"))
    assert valid(candidate["forward_sha256"]) != valid(candidate["reverse_sha256"])
    observations = read("managed.json")
    assert observations["candidate_sha256"] == sha("candidate.json")
    lease(observations["lease"])
    for role, sdk in zip(ROLES, ("2.8.1", "2.33.0")):
        row = observations[role]
        assert row["engine"] == review["images"][role]["engine_sha256"]
        assert row["dispatcher"] == dispatcher and candidate[role]["interruption_profiles"] == 3
        for field in ("decision_sha256", "engine_manifest_sha256", "registry_sha256"):
            valid(candidate[role][field])
        assert row["manifest_sha256"] == valid(candidate[role]["manifest_sha256"])
        assert candidate[role]["images_sha256"] == review["images"][role]["images_sha256"]
        assert row["sdk"] == sdk and row["model_starts"] == 1
        assert row["model_requests"] == 2 and row["http_requests"] == 6
        assert row["foreign_status"] == 404 and row["final_event"] == "response.completed"
        assert row["citation"] == "[docs/MODEL.md:L1-L3]" and row["answer_matches"] and row["stored_matches"]
        media = row["media"]
        assert media["node"] == "7.47.0" and media["status"] == 201 and media["opus"] == 48000
        assert media["session_started"] and media["session_closed"] and media["foreign_hangup"] == 404
        assert not media["service_gst_overrides"]
        assert all(row[k] for k in ("ports_free", "sources_unchanged", "owned_processes_gone",
                                    "stop_durable", "usage_sealed", "private_test_publication"))
        assert not row["service_release_issued"]
        assert len(row["records"]) >= 10 and all(valid(h) for h in row["records"].values())
    assert observations["primary"]["dispatcher"] == observations["fallback"]["dispatcher"]
    recovery = read("recovery.json")
    lease(recovery["lease"])
    assert recovery["candidate_sha256"] == sha("candidate.json")
    moves = recovery["transfers"]
    assert moves["publications"] == [2, 4, 6, 8, 10] and moves["replayed"] == 4
    assert moves["registrations"] == moves["refused"] == 2
    assert moves["exact_checkpoints"] and moves["clients_preserved"] and moves["stopped"]
    assert moves["selected"] == "primary"
    proof = recovery["result"]
    assert proof["model_starts"] == len(proof["chats"]) == 2 and proof["revoked"] == 401
    assert proof["roles"] == ["gateway", "gateway"] and not proof["deployment_authorized"]
    assert all(proof[k] for k in ("observer_replaced", "terminal", "stopped", "sealed", "inherited"))
    valid(proof["history"])


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("No arguments expected")
    managed(preflight())
    print("PASS standard NVFP4 capacity, Live, application, managed clients and recovery on Thor")
