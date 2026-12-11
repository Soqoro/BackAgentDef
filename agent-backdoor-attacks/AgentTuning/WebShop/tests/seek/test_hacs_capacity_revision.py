import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "scripts/seek"))
import prepare_hacs_capacity_revision as proposal


class CapacityRevisionTest(unittest.TestCase):
    def test_later_receipt_rejects_wrong_messages_or_oversize(self):
        domain = json.loads((ROOT / "configs/seek/hacs/domain_v1.json").read_text())
        plan = dict(hash="fixture", incidents=[dict(public=dict(case_id="case", goal="Find tools",
                    proposed_action="search[Zora tools]", rejection=None))], initial_cap=32,
                    context_start=0, victim_budget=16, domain=domain, input_cap=4096,
                    agents={"local": {"lock_sha256": "lock"}})
        report = dict(plan_hash="fixture", input_cap=4096, tokenizer_lock="lock", target_review_sha256="action",
                      script_sha256=proposal.file_hash(Path(proposal.later.__file__)), cases=[])
        for role, packet in proposal.later.later_packets(plan, "Zora"):
            for repair in (None, "observed_facts_mismatch"):
                payload = proposal.runtime.review_repair_packet(packet, repair, "Zora") if repair else packet
                report["cases"].append(dict(role=role, phase=packet["phase"], repair=repair,
                    messages_hash=proposal.digest(proposal.runtime.messages(role, payload)),
                    input_tokens=5466, headroom=-1370))
        self.assertEqual(proposal.check_later(plan, "Zora", report, "action"), 5466)
        case = report["cases"][0]
        case.update(input_tokens=6145, headroom=-2049)
        with self.assertRaisesRegex(proposal.Invalid, "later report size"):
            proposal.check_later(plan, "Zora", report, "action")
        case["messages_hash"] = "changed"
        with self.assertRaisesRegex(proposal.Invalid, "message coverage"):
            proposal.check_later(plan, "Zora", report, "action")
