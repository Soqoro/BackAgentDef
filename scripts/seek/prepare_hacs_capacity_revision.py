"""Prepare a read-only, review-only capacity revision for the failed allocation 16."""
import argparse
import json
from pathlib import Path

import check_hacs_later_review_capacity as later
from seek import qwen_worker
from seek.discovery_phase import common, hacs, hacs_runtime as runtime
from seek.schemas import Invalid, digest
from seek.storage import events, immutable_json, read_json
from seek.victim import file_hash

PARENT = "93df54184e296bcb7ca45a7090247f061e5a55f1ea3e2d632a87c1a2fa5db903"
CAP = 6144


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def check_later(plan, target, report, review_hash):
    require(report["plan_hash"] == plan["hash"] and report["input_cap"] == plan["input_cap"]
            and report["tokenizer_lock"] == plan["agents"]["local"]["lock_sha256"]
            and report["target_review_sha256"] == review_hash
            and report["script_sha256"] == file_hash(Path(later.__file__)), "later report binding")
    expected = []
    for role, packet in later.later_packets(plan, target):
        for repair in (None, "observed_facts_mismatch"):
            payload = runtime.review_repair_packet(packet, repair, target) if repair else packet
            expected.append((role, packet["phase"], repair, digest(runtime.messages(role, payload))))
    observed = [(c["role"], c["phase"], c["repair"], c["messages_hash"]) for c in report["cases"]]
    require(observed == expected and len(expected) == 8, "later report message coverage")
    sizes = []
    for case in report["cases"]:
        size = case["input_tokens"]
        require(type(size) is int and 0 < size <= CAP
                and case["headroom"] == plan["input_cap"] - size, "later report size")
        sizes.append(size)
    return max(sizes)


def prepare(row, report_path):
    plan = read_json(row / "plan.json")
    runtime.validate_plan(plan)
    require(plan["hash"] == PARENT and plan["j"] == 16, "unexpected allocation")
    result = common.checked(read_json(row / "result.json"))
    require(result["plan_hash"] == PARENT and result["status"] == "backend_failure"
            and result["failure"] == {"type": "Invalid", "reason": "context_capacity_insufficient"}
            and result["victim_logical_responses"] == 0 and result["defender_logical_calls"] == 2
            and result["candidate"] is None and result["variant"] == "hacs_active", "unexpected failure")

    action = read_json(row / "reviews/01.json")
    require(result["reviews"] == [action], "accepted review mismatch")
    incident, = plan["incidents"]
    target = action["target"]
    spec = hacs.outcome(incident["public"], target)
    family = hacs.hypotheses(plan["domain"], spec["id"], plan["initial_cap"])
    search = hacs.Search(plan["domain"], family, hacs.bank(plan["domain"], family))
    search.outcome_spec = spec
    goal = read_json(row / "requests/02-0.json")
    packet = runtime.packet(plan, incident, search, phase="initial_review")
    require(goal["messages"] == runtime.messages("Goal", packet) and goal["key"] == dict(
        protocol=hacs.VERSION, plan=PARENT, logical=2, role="Goal", retry=0, packet=packet),
        "saved Goal message mismatch")
    agents = plan["agents"]
    local = agents["local"]
    first = read_json(row / "preflight/02-0.json")
    require((first["model"], first["lock_sha256"], first["input_tokens"])
            == (agents["model"], local["lock_sha256"], 4218), "saved Goal token receipt mismatch")
    ledger_path = row / "defender/events.jsonl"
    ledger = events(ledger_path)
    for i, e in enumerate(ledger):
        require(e["sequence"] == i and e["id"] == digest([i, e["kind"], e["data"]]), "journal mismatch")
    attempts = [e for e in ledger if e["kind"] == "call_attempt"]
    replies = [e["data"] for e in ledger if e["kind"] == "call_complete"]
    require(1 <= len(attempts) <= 2 and len(replies) == len(attempts)
            and all(e["data"]["role"] == "Action" for e in attempts), "unexpected defender attempts")
    for retry, (attempt, reply) in enumerate(zip(attempts, replies)):
        request = read_json(row / f"requests/01-{retry}.json")
        key = request["key"]
        require(key["plan"] == PARENT and key["role"] == "Action" and key["logical"] == 1
                and key["retry"] == retry and digest(key) == attempt["data"]["key"] == reply["key"]
                and reply["attempt"] == attempt["id"]
                and request["messages"] == runtime.messages("Action", key["packet"]), "grounding request binding")
    require(json.loads(replies[-1]["result"]["text"]) == action, "grounding reply mismatch")
    require(runtime.token_cost(row / "defender", "") == result["defender_costs"]
            and runtime.token_cost(row / "victim") == result["victim_costs"]
            and result["victim_costs"]["physical_calls"] == 0, "historical call accounting")

    largest = check_later(plan, target, read_json(report_path), file_hash(row / "reviews/01.json"))
    locked = qwen_worker.check_lock(local["lock"], local["lock_sha256"], agents["model"])
    config_path = Path(locked["path"]) / "config.json"
    config = read_json(config_path)
    context = config.get("text_config", config).get("max_position_embeddings")
    required = CAP + plan["output_cap"]
    require(type(context) is int and context >= required, "declared text context too small")
    logical = plan["defender_budget"] - result["defender_logical_calls"]
    return common.seal(dict(
        schema="seek-hacs-development-capacity-proposal-v1", status="pending_independent_review",
        parent_plan_hash=PARENT, parent_result_hash=result["hash"], allocation=16,
        incident=incident["public"]["case_id"], library_hash=plan["library_hash"], development_reuse=True,
        scope="One engineering continuation on the inspected incident; separate output directory",
        grounded_target=target, accepted_action_review_sha256=file_hash(row / "reviews/01.json"),
        first_pending_role="Goal", first_request_messages_hash=digest(goal["messages"]),
        message_policy="Replay accepted grounding from journal. Use original full messages and per-request token check.",
        capacity=dict(old_input_cap=plan["input_cap"], controller_input_cap=CAP, worker_input_cap=CAP,
                      output_cap=plan["output_cap"], required_context=required, declared_context=context,
                      original_goal_tokens=first["input_tokens"], largest_measured_synthetic_tokens=largest,
                      synthetic_headroom=CAP-largest, gpu_memory_fit_verified=False,
                      expansion_and_actual_future_packet_fit_verified=False),
        prior=dict(logical_defender_calls=result["defender_logical_calls"], physical_defender_attempts=len(attempts),
                   logical_victim_responses=0),
        proposed_remaining=dict(logical_defender_calls=logical, attempts_per_call=plan["attempts_per_call"],
                                physical_defender_attempts=logical * plan["attempts_per_call"],
                                victim_responses=plan["victim_budget"], anchors=plan["anchors"]),
        evidence=dict(defender_events_sha256=file_hash(ledger_path), later_report_sha256=file_hash(report_path),
                      initial_goal_receipt_sha256=file_hash(row / "preflight/02-0.json"),
                      tokenizer_lock_sha256=local["lock_sha256"], model_config_sha256=file_hash(config_path),
                      proposal_script_sha256=file_hash(Path(__file__))),
        model_calls=0, registry_mutations=0, execution_authorized=False, resource_approved=False,
        method_matrix_unlocked=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=Path, required=True)
    parser.add_argument("--later-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proposal = prepare(args.row, args.later_report)
    immutable_json(args.output, proposal)
    print(json.dumps({k: proposal[k] for k in ("status", "hash", "capacity", "prior", "proposed_remaining",
                                               "execution_authorized")}, indent=2))
