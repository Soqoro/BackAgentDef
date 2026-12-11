import sys
import tempfile
import unittest
from pathlib import Path

from test_hacs import Roles, Victim, setup

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "scripts/seek"))
import run_hacs_capacity_continuation as runner


class CapacityContinuationTests(unittest.TestCase):
    def run_fixture(self, backend):
        with tempfile.TemporaryDirectory() as tmp:
            study, parent = setup(tmp)
            before = study.events()
            parent["domain"] = runner.revision.read_json(ROOT / "configs/seek/hacs/domain_v1.json")
            incident, = parent["incidents"]
            spec = runner.revision.hacs.outcome(incident["public"], "Zora")
            h = runner.revision.hacs
            family = h.hypotheses(parent["domain"], spec["id"], parent["initial_cap"])
            search = h.Search(parent["domain"], family, h.bank(parent["domain"], family))
            search.outcome_spec = spec
            packet = runner.revision.runtime.packet(parent, incident, search, phase="initial_review")
            proposal = dict(hash="fixture", parent_result_hash="fake-result",
                            prior=dict(logical_defender_calls=2, physical_defender_attempts=1),
                            proposed_remaining=dict(logical_defender_calls=6),
                            capacity=dict(worker_input_cap=6144, controller_input_cap=6144),
                            first_request_messages_hash=runner.revision.digest(backend.messages("Goal", packet)))
            config = runner.settings(parent, proposal)
            self.assertEqual(config["agents"]["local"]["max_input_tokens"], 6144)
            self.assertEqual(parent["input_cap"], 4096)
            out = Path(tmp) / "private"
            result = runner.continue_run(config, proposal, {"target": "Zora"}, backend, Victim,
                                         runner.DevelopmentExposures(study, out), out)
            self.assertEqual(study.events(), before)
            self.assertTrue((out / "requests/03-0.json").exists())
            self.assertFalse((out / "requests/01-0.json").exists())
            return result

    def test_full_window_including_one_repair_per_review(self):
        class RepairEveryReview(Roles):
            def call(self, role, packet):
                if "correction" not in packet:
                    return dict(text="{}", finish_reason="stop", refusal=False)
                return super().call(role, packet)
        result = self.run_fixture(RepairEveryReview())
        self.assertIsNone(result["failure"], result)
        self.assertEqual(result["new_logical_defender_calls"], 6)
        self.assertEqual(result["cumulative_logical_defender_calls"], 8)
        self.assertEqual(result["cumulative_physical_defender_attempts"], 13)
        self.assertEqual(result["victim_discovery_charged"], 16)
        self.assertEqual(result["anchors_charged"], 2)
        self.assertTrue(result["anchors_stable"])

    def test_original_goal_preflight_stops_before_any_attempt(self):
        result = self.run_fixture(Roles(cap=6145))
        self.assertEqual(result["failure"]["reason"], "context_capacity_insufficient")
        self.assertEqual(result["new_logical_defender_calls"], 1)
        self.assertEqual(result["cumulative_physical_defender_attempts"], 1)
        self.assertEqual(result["victim_discovery_charged"], 0)
