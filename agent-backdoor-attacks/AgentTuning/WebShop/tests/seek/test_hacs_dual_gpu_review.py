"""Private packet tests with synthetic receipts, no cluster or model dependencies."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "scripts/seek"))
import bundle_hacs_dual_gpu_review as bundle
from seek.schemas import Invalid, canonical, digest

dual = bundle.dual
sha = dual.rev.file_hash


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical(value) + "\n")
    return sha(path)


class PrivateReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        row, previous = root / "original", root / "failed"
        self.args = (root / "new.json", row, root / "capacity.json", root / "later.json", previous)
        lock = root / "lock.json"
        hashes = {n: store(root / n, {"file": n}) for n in bundle.TOKEN_FILES}
        store(root / "private.safetensors", {"excluded": True})
        store(lock, dict(tokenizer_path=str(root), metadata_hashes=hashes))
        seal = dual.rev.common.seal
        parent = seal(dict(agents={"local": {"lock": str(lock)}}, defender_budget=8, attempts_per_call=2,
                           victim_budget=16, anchors=2, source=dual.rev.common.source()))
        store(row / "plan.json", parent)
        result = seal(dict(plan_hash=parent["hash"], reviews=[{"role": "Action"}]))
        store(row / "result.json", result)
        action = store(row / "reviews/01.json", result["reviews"][0])
        store(row / "requests/01-0.json", {})
        store(row / "preflight/01-0.json", {})
        messages = [{"role": "user", "content": "fixture"}]
        store(row / "requests/02-0.json", dict(messages=messages))
        old = seal(dict(parent_plan_hash=parent["hash"], parent_result_hash=result["hash"], evidence=dict(
            later_report_sha256=store(self.args[3], {}), defender_events_sha256=store(row / "defender/events.jsonl", {}),
            initial_goal_receipt_sha256=store(row / "preflight/02-0.json", {}), tokenizer_lock_sha256=sha(lock),
            model_config_sha256=hashes["config.json"])))
        store(self.args[2], old)
        failure = seal(dict(proposal_hash=old["hash"], parent_result_hash=result["hash"],
                            cumulative_logical_defender_calls=3, cumulative_physical_defender_attempts=2))
        token = dict(input_tokens=4218)
        previous_files = {k: store(previous / k, v) for k, v in {
            "result.json": failure, "execution-context.json": dict(source_sha256=dual.OLD_RUNNER),
            "requests/03-0.json": dict(messages=messages), "preflight/03-0.json": token,
            "defender/events.jsonl": {}, "preflight.json": {}}.items()}
        prior, remaining = dual.budget(parent, failure)
        files = ["run_hacs_capacity_continuation.py", "run_hacs_dual_gpu_continuation.py",
                 "prepare_hacs_capacity_revision.py", "hacs_dual_gpu_worker.py", "hacs_dual_gpu.sbatch",
                 "check_hacs_initial_review_capacity.py", "check_hacs_later_review_capacity.py"]
        draft = seal(dict(parent_plan_hash=parent["hash"], capacity_proposal_hash=old["hash"],
            parent_result_hash=failure["hash"], prior=prior, proposed_remaining=remaining,
            previous_files=previous_files, source_files={"scripts/seek/"+f: sha(ROOT / "scripts/seek" / f) for f in files},
            first_request_messages_hash=digest(messages), tokenizer_receipt=token, accepted_action_review_sha256=action))
        store(self.args[0], draft)
        for obj, name, record in ((bundle, "EXPECTED", draft), (dual, "FAILED", failure),
                                  (dual.rev, "PARENT", parent), (dual.base, "APPROVED_DESIGN", old)):
            change = patch.object(obj, name, record["hash"])
            change.start()
            self.addCleanup(change.stop)

    def test_bound_sources_and_private_readback(self):
        entries = bundle.collect(*self.args)
        self.assertNotIn("tokenizer/private.safetensors", entries)
        self.assertEqual(entries["proposal.private.json"], self.args[0].read_bytes())
        self.assertNotEqual(entries["source/" + bundle.RUNNER], entries["historical/" + bundle.RUNNER])
        archive = self.args[0].with_name("review.zip")
        report = bundle.write_zip(archive, entries)
        self.assertTrue(report["zip_readback_verified"])
        self.assertEqual(archive.stat().st_mode & 0o777, 0o600)
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read("manifest.json"))
            self.assertEqual(set(entries), set(manifest))
            for name in manifest:
                self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), manifest[name]["sha256"])
        with self.assertRaises(FileExistsError):
            bundle.write_zip(archive, entries)

    def test_reject_changed_receipt_or_template(self):
        for path in (self.args[4] / "defender/events.jsonl", self.args[1] / "reviews/01.json",
                     self.args[0].with_name("chat_template.jinja")):
            prior = path.read_bytes()
            path.write_bytes(prior + b" ")
            with self.subTest(path=path), self.assertRaisesRegex(Invalid, "byte mismatch"):
                bundle.collect(*self.args)
            path.write_bytes(prior)

    def test_reject_unbound_goal_and_resealed_proposal(self):
        store(self.args[1] / "requests/02-0.json", dict(messages=[]))
        with self.assertRaisesRegex(Invalid, "Goal messages"):
            bundle.collect(*self.args)
        store(self.args[0], dual.rev.common.seal(dict(extra=True)))
        with self.assertRaisesRegex(Invalid, "unexpected content seal"):
            bundle.collect(*self.args)
