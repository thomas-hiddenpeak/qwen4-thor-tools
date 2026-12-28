"""Verify a real Thor publication, separately from the isolated NVFP4 runs."""
import hashlib
import json
from pathlib import Path
import re
import sys

if not __debug__ or (__name__ == "__main__" and len(sys.argv) != 1):
    raise SystemExit("Run with assertions enabled and no arguments")
HERE = Path(__file__).resolve().parent
PAIR = HERE.parent / "nvfp4-managed-20261229"
OLD = HERE.parent / "native-device-20261228"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid(value):
    assert re.fullmatch("[0-9a-f]{64}", value) and len(set(value)) > 1
    return value


def checked(row):
    assert row["status"] == "COMPLETED" and row["child_returncode"] == 0
    assert row["compute_backend"] == "nvml" and row["lease_inherited_by_child"]
    assert row["released"] and row["performance_acceptance"] is False
    session = row["nvml_session"]
    assert session["status"] == "OK" and session["worker_reaped"]
    assert session["queries"] == session["completed_queries"] > 0
    assert session["worker_returncode"] == 0
    for name in ("exit.json", "nvml-queries.jsonl", "events.jsonl"):
        valid(row["sha256"][name])


def compare_transactions(host, receipt, candidate, managed):
    proof = host["proof"]
    assert proof["rehearsal"] is False and host["rehearsal"]["rehearsal"] is True
    for item in (proof, host["rehearsal"]):
        assert item["archive_items"] == 3 and item["archived_paths"] >= 3
        assert item["prior_two_generations"] and item["old_bundles_unchanged"]
        assert item["previous_checkpoint"] == "version-registration.previous"
        assert valid(item["old_intent_sha256"]) != valid(item["new_intent_sha256"])
        assert item["previous_sha256"] != item["current_sha256"]
        assert item["host_approval"] == receipt["approval_sha256"]
        assert item["location"] == receipt["location_sha256"]
        assert item["fallback"] == candidate["fallback"]["manifest_sha256"]
        assert valid(item["previous_sha256"]) == item["frozen_sha256"]
        assert valid(item["candidate_sha256"]) == item["current_sha256"]
        assert not item["model_actions"]
        assert item["dispatcher"] == managed["primary"]["dispatcher"]
        assert item["manifest"] == candidate["primary"]["manifest_sha256"]
    for field in ("previous_sha256", "old_intent_sha256", "archived_paths"):
        assert host["rehearsal"][field] == proof[field]


def main():
    receipt = read(HERE / "issued.json")
    host = read(HERE / "host.json")
    prior = read(OLD / "issued.json")
    candidate = read(PAIR / "candidate.json")
    managed = read(PAIR / "managed.json")
    pair_host = read(PAIR / "host.json")
    assert receipt["status"] == "PASS" and receipt["stage"] == "installed"
    assert managed["candidate_sha256"] == receipt["candidate_sha256"] == sha(PAIR / "candidate.json")
    assert valid(candidate["primary"]["manifest_sha256"]) != valid(candidate["fallback"]["manifest_sha256"])
    for key in ("primary", "fallback"):
        assert managed[key]["manifest_sha256"] == candidate[key]["manifest_sha256"]
        assert managed[key]["dispatcher"] == valid(pair_host["control"]["files"]["q4t"]["sha256"])
    assert receipt["device_record_sha256"] == sha(HERE / "host.json")
    assert receipt["predecessor"] == prior["publication"]
    assert host["arch"] == "aarch64" and "Thor" in host["model"]
    assert receipt["model_content"] == read(PAIR / "capacity.json")["content"]
    assert receipt["operator_hours"] == 0 and receipt["operator_state"] == "deferred_to_v1"
    phase = receipt["source_phase"]
    assert re.fullmatch("[a-f0-9]{40}", phase["commit"])
    assert phase["conclusion"] == "success" and phase["arch"] == "arm64"
    assert int(phase["run_id"]) > 0
    # The operator separately verifies the GitHub run before installation.
    run = read(HERE / "phase.json")
    assert sha(HERE / "phase.json") == receipt["phase_record_sha256"]
    assert run["head_sha"] == phase["commit"] == host["reviewed_commit"]
    assert run["id"] == phase["run_id"] and run["head_branch"] == "main"
    assert run["path"] == ".github/workflows/host-checks.yml"
    assert run["status"] == "completed" and run["conclusion"] == "success"
    assert run["event"] == "workflow_dispatch" and run["arm64"] is True
    assert run["source_inputs"] == sha(PAIR / "change-validation.json")
    assert run["candidate_sha256"] == receipt["candidate_sha256"]
    assert receipt["archive_plan_sha256"] == valid(pair_host["plan"]["plan_sha256"])
    assert receipt["approval_sha256"] == valid(host["proof"]["host_approval"])
    assert receipt["location_sha256"] == valid(host["proof"]["location"])
    assert receipt["retired_approval_sha256"] == prior["approval_sha256"]
    assert receipt["approval_sha256"] != receipt["retired_approval_sha256"]
    assert host["admin"]["uid"] == 0 and host["admin"]["mode"] == "0444"
    assert host["admin"]["approvals"] == 2 and host["admin"]["locations"] == 1
    assert host["admin"]["prior_preserved"] and not host["admin"]["service_writable"]
    for key in ("rehearsal", "registration", "health"):
        checked(host["leases"][key])
    compare_transactions(host, receipt, candidate, managed)
    stopped, final = host["registration"], receipt["publication"]
    assert stopped["model_starts"] == 0 and final["model_starts"] == 1
    for pub in (stopped, final):
        assert pub["status"] == "PASS" and pub["desired"] == "STOPPED"
        assert pub["publication_revision"] == 800 == prior["publication"]["publication_revision"] + 2
        assert pub["profile_budget_preserved"] and pub["protected_files"] == 13
        assert pub["engine"] == managed["primary"]["engine"]
        for key in ("primary", "fallback"):
            assert pub[key] == valid(candidate[key]["manifest_sha256"])
            assert pub[key] != prior["publication"][key]
    assert stopped["version_revision"] == 329 and stopped["profile_revision"] == 200
    assert stopped["previous_profile_revision"] == prior["publication"]["profile_revision"]
    health = host["health"]
    assert health["authenticated_chat"] == 200 and health["answer"] == "42"
    assert health["unauthenticated"] == 401 and health["model_generation"] == 1
    assert health["engine"] == final["engine"] and health["manifest"] == final["primary"]
    assert health["selected"] == "primary" and not health["fallback_consumed"]
    assert all(health[k] for k in ("business_ready", "stop_durable", "cleanup_confirmed",
                                    "usage_sealed", "ports_free", "no_active_roles"))
    for key in ("version_revision", "profile_revision"):
        assert stopped[key] <= final[key] == health[key]
    assert host["verified_on_disk"] and host["registration_replayed"] is False
    print("PASS installed NVFP4 pair, independent bindings, retained history and STOPPED after Chat")


if __name__ == "__main__":
    main()
