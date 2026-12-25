"""Synthetic private files only. No Slurm, models or registry."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "scripts/seek"))
import prepare_hacs_timeout_review as review
from seek.schemas import Invalid, digest
from seek.storage import Journal, immutable_json, read_json


class TimeoutReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "failed"
        parent = review.seal(dict(agents=dict(timeout_seconds=300, local=dict(startup_seconds=1800)),
                                  defender_budget=8, attempts_per_call=2, victim_budget=16, anchors=2))
        goal = dict(key=dict(role="Goal", retry=0, plan=parent["hash"], logical=2), messages=["fixture"])
        receipt = dict(model="fixture", lock_sha256="lock", input_tokens=4218)
        prior = review.seal(dict(parent_plan_hash=parent["hash"], parent_result_hash=review.dual.FAILED,
                                 placement={}, tokenizer_receipt=receipt, cumulative_physical_ceiling=12,
                                 normal_discovery_before_final_reviews=8, first_request_messages_hash=digest(goal["messages"])))
        self.history = {k: json.dumps(v).encode() for k, v in {
            "proposal.private.json": prior, "original/plan.json": parent,
            "original/requests/02-0.json": goal}.items()}
        key = dict(goal["key"], plan=prior["hash"], logical=4)
        self.journal = Journal(self.run / "defender")
        with patch("seek.storage.time.time", side_effect=[1000, 1013.43, 1314.25]):
            self.journal.emit("logical_defender_call", dict(number=4, role="Goal", phase="initial_review"))
            with self.assertRaises(Invalid):
                self.journal.call(key, "defender", "hacs_review", 10, self.fail_request)
        decision = dict(plan_hash=prior["hash"], fixture=True)
        worker = dict(status="ready", placement={}, weight_hashes_verified=True,
                      model="fixture", lock_sha256="lock", packages=review.dual.worker.PACKAGES,
                      device_map={"a": 0, "b": 1}, devices=[dict(name="fixture")]*2, loaded_free_bytes=[100, 200])
        result = review.seal(dict(proposal_hash=prior["hash"], parent_result_hash=review.dual.FAILED,
            simulated=False, status="backend_failure", failure=dict(type="Invalid", reason="local defender timeout"),
            search_facts=dict(evidence_count=0), candidate=None, anchors_stable=None, new_logical_defender_calls=1,
            cumulative_logical_defender_calls=4, cumulative_physical_defender_attempts=3,
            defender_costs=dict(physical_calls=1), victim_costs=dict(physical_calls=0),
            victim_discovery_charged=0, anchors_charged=0))
        for name, value in {
            "result.json": result, "execution-context.json": dict(proposal_hash=prior["hash"], slurm_job=review.JOB),
            "review.private.json": decision, "requests/04-0.json": dict(goal, key=key),
            "preflight/04-0.json": receipt, "worker-starts/01.json": dict(seconds=265.97, runtime=worker)
        }.items():
            immutable_json(self.run / name, value)
        for obj, name, value in ((review.previous, "EXPECTED", prior["hash"]),
                                 (review, "RESULT", result["hash"]), (review, "REVIEW", digest(decision))):
            change = patch.object(obj, name, value)
            change.start()
            self.addCleanup(change.stop)

    @staticmethod
    def fail_request():
        raise Invalid("local defender timeout")

    def test_packet_preserves_inputs_and_limits(self):
        err = self.root / "job.err"
        sentinel = f"private log at {self.root}"
        err.write_text(sentinel + "\nFalling back to torch implementation")
        out = self.root / "packet"
        before = {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        p, bundle = review.package(self.history, self.run, err, out)
        self.assertEqual(p["observations"]["attempt_to_failure_seconds"], 300.82)
        self.assertEqual(p["observations"]["victim_journal"], "absent")
        self.assertIsNone(p["observations"]["generated_tokens"])
        self.assertTrue(p["stderr_indicators"][review.JOB]["torch_fallback"])
        self.assertIsNone(p["stderr_indicators"]["1136236_0"])
        self.assertEqual(p["budget"]["existing_remaining_logical"], 4)
        self.assertEqual(p["budget"]["proposed_logical_limit"], 9)
        self.assertEqual(p["budget"]["remaining_physical"], 9)
        self.assertEqual(p["budget"]["repairs_available_on_five_call_path"], 4)
        self.assertFalse(any(v for k, v in p.items() if k.endswith(("_authorized", "_approved"))))
        self.assertTrue(bundle["zip_readback_verified"])
        with ZipFile(out / "review.private.zip") as packet:
            self.assertEqual(review.checked(json.loads(packet.read("proposal.private.json"))), p)
            self.assertEqual(json.loads(packet.read("proposal.private.json")), read_json(out / "proposal.private.json"))
            self.assertEqual(packet.read("timeout/result.json"), before[self.run / "result.json"])
            for name in packet.namelist():
                self.assertNotIn(sentinel.encode(), packet.read(name))
        self.assertEqual(before, {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()})
        with self.assertRaises(FileExistsError):
            review.package(self.history, self.run, err, out)

    def test_changed_facts_rejected(self):
        for path, key, bad in (("execution-context.json", "slurm_job", "1137151"),
                               ("preflight/04-0.json", "input_tokens", 4096),
                               ("requests/04-0.json", "messages", ["changed"]),
                               ("result.json", "status", "done")):
            file = self.run / path
            raw = file.read_bytes()
            file.write_text(json.dumps({**json.loads(raw), key: bad}))
            with self.subTest(path=path), self.assertRaises(Invalid):
                review.inspect(self.history, self.run)
            file.write_bytes(raw)

    def test_extra_attempt_rejected(self):
        self.journal.emit("call_attempt", {})
        with self.assertRaisesRegex(Invalid, "unexpected defender events"):
            review.inspect(self.history, self.run)

    def test_log_absence_and_shared_warning_are_distinct(self):
        err = self.root / "previous.err"
        self.assertIsNone(review.warning_indicators(err))
        err.write_text("unrelated log")
        self.assertFalse(review.warning_indicators(err)["torch_fallback"])
        err.write_text("[transformers] Falling back to torch implementation")
        self.assertTrue(review.warning_indicators(err)["torch_fallback"])

    def test_disconnected_failure_rejected_even_with_fresh_event_id(self):
        file = self.run / "defender/events.jsonl"
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        rows[-1]["data"]["attempt"] = "other"
        rows[-1]["id"] = digest([2, "call_failed", rows[-1]["data"]])
        file.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(Invalid, "failed attempt"):
            review.inspect(self.history, self.run)

    def test_victim_activity_rejected(self):
        Journal(self.run / "victim/journal").emit("call_attempt", {})
        with self.assertRaisesRegex(Invalid, "victim journal"):
            review.inspect(self.history, self.run)

    def test_partial_journal_rejected(self):
        file = self.run / "defender/events.jsonl"
        file.write_bytes(file.read_bytes().rstrip())
        with self.assertRaisesRegex(Invalid, "incomplete defender journal"):
            review.inspect(self.history, self.run)


if __name__ == "__main__":
    unittest.main()
