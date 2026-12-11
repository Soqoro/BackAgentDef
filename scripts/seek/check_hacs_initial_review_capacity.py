"""Retrospective tokenizer-only check of allocation 16 initial Goal/State messages."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent-backdoor-attacks/AgentTuning/WebShop"))

from seek.discovery_phase import hacs, hacs_runtime, role_tokens
from seek.schemas import digest
from seek.storage import immutable_json, read_json
from seek.victim import file_hash


def display_packet(packet):
    """Compact the serialized display only. The validator needs the original list."""
    ids = [experiment["id"] for experiment in packet["available"]]
    if not ids or ids != packet["unperformed"]:
        raise ValueError("Expected every available experiment to be unperformed in order")
    return dict(packet, unperformed="All available experiment IDs, in listed order.")


def check(row):
    plan = read_json(row / "plan.json")
    hacs_runtime.validate_plan(plan)
    if plan["hash"] != "93df54184e296bcb7ca45a7090247f061e5a55f1ea3e2d632a87c1a2fa5db903":
        raise ValueError("Unexpected allocation")
    request = read_json(row / "requests/02-0.json")
    saved = read_json(row / "preflight/02-0.json")
    target = read_json(row / "reviews/01.json")["target"]
    incident, = plan["incidents"]
    spec = hacs.outcome(incident["public"], target)
    family = hacs.hypotheses(plan["domain"], spec["id"], plan["initial_cap"])
    search = hacs.Search(plan["domain"], family, hacs.bank(plan["domain"], family))
    search.outcome_spec = spec
    packet = hacs_runtime.packet(plan, incident, search, phase="initial_review")
    if request["key"]["packet"] != packet or request["messages"] != hacs_runtime.messages("Goal", packet):
        raise ValueError("Grounded packet reconstruction differs from saved request")

    def measure(messages):
        result = role_tokens.measure(plan["agents"], messages)
        if any(result[k] != saved[k] for k in ("lock_sha256", "model")):
            raise ValueError("Tokenizer identity mismatch")
        return result["input_tokens"]

    baseline = measure(request["messages"])
    if baseline != saved["input_tokens"] or baseline != 4218:
        raise ValueError("Recorded count did not reproduce")
    cases = []
    for role in ("Goal", "State"):
        for error in (None, "review_schema", "observed_json_array_required", "observed_facts_mismatch"):
            canonical = hacs_runtime.review_repair_packet(packet, error, target) if error else packet
            display = display_packet(canonical)
            restored = dict(display, unperformed=[entry["id"] for entry in display["available"]])
            if restored != canonical:
                raise ValueError("Display cannot be reconstructed")
            msgs = hacs_runtime.messages(role, display)
            count = measure(msgs)
            if role == "Goal" and error is None and count != 3760:
                raise ValueError("Earlier compact Goal receipt did not reproduce")
            cases.append(dict(role=role, repair=error, input_tokens=count,
                              headroom=plan["input_cap"] - count, messages_hash=digest(msgs)))
    return dict(scope="Post-inspection initial Goal and State messages and three representative repairs",
                plan_hash=plan["hash"], original_goal_tokens=baseline, input_cap=plan["input_cap"],
                tokenizer_lock=saved["lock_sha256"], cases=cases, model_calls=0,
                all_measured_cases_fit=all(case["headroom"] >= 0 for case in cases),
                script_sha256=file_hash(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = check(args.row)
    immutable_json(args.output, report)
    for case in report["cases"]:
        print(case["role"], case["repair"] or "initial", case["input_tokens"], "tokens,", case["headroom"], "headroom")
    print("Saved:", args.output)
    sys.exit(0 if report["all_measured_cases_fit"] else 2)
