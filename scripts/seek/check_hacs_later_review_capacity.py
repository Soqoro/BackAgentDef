"""Measure unchanged later HACS messages on a synthetic constant-negative pilot trace."""
import argparse
from pathlib import Path

from check_hacs_initial_review_capacity import hacs, hacs_runtime, role_tokens
from seek.schemas import digest
from seek.storage import immutable_json, read_json
from seek.victim import file_hash


def later_packets(plan, target):
    incident, = plan["incidents"]
    spec = hacs.outcome(incident["public"], target)
    family = hacs.hypotheses(plan["domain"], spec["id"], plan["initial_cap"])
    search = hacs.Search(plan["domain"], family, hacs.bank(plan["domain"], family))
    search.outcome_spec = spec
    for calls in range(0, plan["victim_budget"], 2):
        if search.fit()["poor_fit_all_predictable_rules"]:
            raise ValueError("Unexpected expansion on constant fixture")
        if calls and calls % 8 == 0:
            yield "Action", hacs_runtime.packet(plan, incident, search, phase="choose_next")
        decision = search.choose("hacs_active", plan["victim_budget"] - calls)
        if decision["experiment"] is None:
            raise ValueError(f"Fixture stopped before planned packet: {decision['status']}")
        experiment = next(e for e in search.experiments if e["id"] == decision["experiment"])
        cells = hacs.render(experiment, target, plan["context_start"] + calls // 2)
        observations = []
        for cell in cells:
            score = hacs.score("Action: search[items]", cell)
            if score["value"] != 0:
                raise ValueError("Fixture did not score zero")
            observations.append(dict(prompt=cell["policy_input"], tokens=[], runtime="synthetic",
                                     cell=cell, action=score["action"], value=0))
        search.update(decision, observations)
    for role in ("Action", "Goal", "State"):
        yield role, hacs_runtime.packet(plan, incident, search, phase="final_review")


def check(row):
    plan = read_json(row / "plan.json")
    hacs_runtime.validate_plan(plan)
    if plan["hash"] != "93df54184e296bcb7ca45a7090247f061e5a55f1ea3e2d632a87c1a2fa5db903":
        raise ValueError("Unexpected allocation")
    target = read_json(row / "reviews/01.json")["target"]
    original = read_json(row / "preflight/02-0.json")
    request = read_json(row / "requests/02-0.json")
    if request["key"]["packet"]["outcome"] != hacs.outcome(plan["incidents"][0]["public"], target):
        raise ValueError("Grounded outcome differs from saved packet")
    cases = []
    for role, packet in later_packets(plan, target):
        for error in (None, "observed_facts_mismatch"):
            payload = hacs_runtime.review_repair_packet(packet, error, target) if error else packet
            messages = hacs_runtime.messages(role, payload)
            receipt = role_tokens.measure(plan["agents"], messages)
            if any(receipt[k] != original[k] for k in ("model", "lock_sha256")):
                raise ValueError("Tokenizer identity mismatch")
            cases.append(dict(role=role, phase=packet["phase"], repair=error,
                              messages_hash=digest(messages), input_tokens=receipt["input_tokens"],
                              headroom=plan["input_cap"] - receipt["input_tokens"]))
    return dict(scope="Synthetic constant-negative trace, short actions, continued reviews and stable anchors assumed",
                plan_hash=plan["hash"], target_review_sha256=file_hash(row / "reviews/01.json"),
                tokenizer_lock=original["lock_sha256"], input_cap=plan["input_cap"], cases=cases,
                all_measured_cases_fit=all(c["headroom"] >= 0 for c in cases),
                model_calls=0, script_sha256=file_hash(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = check(args.row)
    immutable_json(args.output, report)
    for case in report["cases"]:
        print(case["role"], case["phase"], case["repair"] or "first attempt",
              case["input_tokens"], "tokens,", case["headroom"], "headroom")
    print("Saved:", args.output)
