"""Reject stale transfers and invalid resource evidence without a device."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1] / "engine/docs/evidence"
quota = runpy.run_path(str(ROOT / "nvfp4-managed-20261229/verify.py"))["quota"]
compare = runpy.run_path(str(ROOT / "nvfp4-device-20261229/verify.py"))["compare_transactions"]


def key(text):
    return sha256(text.encode()).hexdigest()


class Qualification(unittest.TestCase):
    def test_quota_failures(self):
        row = dict(enabled=True, event="server_destroyed", poisoned=False,
                   scope="process_requested_cuda_bytes", physical_ram_limit=False,
                   peak_bytes=1024, limit_bytes=118728574156)
        counters = ("entries", "live_bytes", "pending_bytes", "unknown_bytes",
                    "charged_bytes", "byte_rejections", "entry_rejections",
                    "stream_rejections", "contract_failures", "backend_failures")
        row.update(dict.fromkeys(counters, 0))
        quota(row)
        for name in counters:
            with self.subTest(name=name), self.assertRaises(AssertionError):
                quota(dict(row, **{name: 1}))
        for peak in (0, row["limit_bytes"] + 1):
            with self.assertRaises(AssertionError):
                quota(dict(row, peak_bytes=peak))

    def test_rehearsal_cannot_replace_registration(self):
        proof = dict(rehearsal=False, archive_items=3, archived_paths=10,
                     prior_two_generations=True, old_bundles_unchanged=True,
                     previous_checkpoint="version-registration.previous",
                     old_intent_sha256=key("old"), new_intent_sha256=key("new"),
                     previous_sha256=key("before"), current_sha256=key("after"),
                     frozen_sha256=key("before"), candidate_sha256=key("after"),
                     host_approval=key("approval"), location=key("location"),
                     fallback=key("fallback"), manifest=key("primary"),
                     dispatcher=key("controller"), model_actions=False)
        host = dict(proof=proof, rehearsal=dict(proof, rehearsal=True))
        receipt = dict(approval_sha256=key("approval"), location_sha256=key("location"))
        candidate = {role: dict(manifest_sha256=key(role)) for role in ("primary", "fallback")}
        managed = dict(primary=dict(dispatcher=key("controller")))
        compare(host, receipt, candidate, managed)
        for field in ("old_intent_sha256", "host_approval", "fallback", "location", "dispatcher"):
            changed = deepcopy(host)
            changed["rehearsal"][field] = key("different")
            with self.subTest(field=field), self.assertRaises(AssertionError):
                compare(changed, receipt, candidate, managed)
        for change in (dict(rehearsal=True), dict(current_sha256=key("before"),
                                                candidate_sha256=key("before"))):
            with self.assertRaises(AssertionError):
                compare(dict(host, proof=dict(proof, **change)), receipt, candidate, managed)
