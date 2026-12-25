"""Reconcile job 1148160 and package a proposed change. CPU and saved artifacts only."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import bundle_hacs_dual_gpu_review as previous
from seek.discovery_phase.common import checked, seal
from seek.schemas import canonical, digest
from seek.storage import immutable_json


dual = previous.dual
require = previous.require
JOB = "1148160"
RESULT = "b05c069a5ed127749800be250c6f9f912b4cde8cde1ad626f76a62f57e1a1cfb"
REVIEW = "3e548b1f809678a309babe655301fbb026e261bb97ace3ed8770d7e652a32251"
DOC = "docs/seek/HACS_TIMEOUT_REVIEW.md"
SCRIPT = "scripts/seek/prepare_hacs_timeout_review.py"
TEST = previous.WEB + "/tests/seek/test_hacs_timeout_review.py"


def verify_journal(raw, key):
    require(raw.endswith(b"\n"), "incomplete defender journal")
    rows = [json.loads(line) for line in raw.splitlines()]
    require([r["kind"] for r in rows] == ["logical_defender_call", "call_attempt", "call_failed"],
            "unexpected defender events")
    for i, row in enumerate(rows):
        require(row["sequence"] == i and row["id"] == digest([i, row["kind"], row["data"]]),
                "event identity mismatch")
    logical, attempt, failed = rows
    binding = dict(key=digest(key), category="defender", phase="hacs_review")
    require(logical["data"] == dict(number=4, role="Goal", phase="initial_review")
            and attempt["data"] == dict(binding, input_hash=digest(key), role="Goal", retry=0)
            and failed["data"] == dict(binding, attempt=attempt["id"], error_type="Invalid"),
            "failed attempt does not match Goal request")
    # Event IDs cover sequence, kind and data, but exclude the wall clock.
    times = [r["time"] for r in rows]
    require(all(type(t) in (float, int) and math.isfinite(t) for t in times) and times == sorted(times),
            "invalid journal times")
    return dict(pre_attempt_seconds=round(times[1] - times[0], 3),
                attempt_to_failure_seconds=round(times[2] - times[1], 3))


def proposal_budget(original, prior, result):
    logical = result["cumulative_logical_defender_calls"]
    physical = result["cumulative_physical_defender_attempts"]
    limit = original["defender_budget"]
    ceiling = prior["cumulative_physical_ceiling"]
    require((logical, physical, limit, ceiling, original["attempts_per_call"],
             original["victim_budget"], original["anchors"]) == (4, 3, 8, 12, 2, 16, 2),
            "unexpected cumulative accounting")
    initial = ["Goal", "State"]
    final = ["Action", "Goal", "State"]
    needed = len(initial) + len(final)
    remaining = ceiling - physical
    return dict(spent_logical=logical, spent_physical=physical, existing_logical_limit=limit,
                existing_remaining_logical=limit - logical, required_reviews=needed,
                additional_logical_requested=needed - (limit - logical),
                proposed_logical_limit=logical + needed, proposed_initial=initial, proposed_final=final,
                physical_limit=ceiling, remaining_physical=remaining, attempts_per_call=2,
                repairs_available_on_five_call_path=remaining - needed,
                victim_limit=original["victim_budget"], anchors=original["anchors"],
                ordinary_discovery_responses=prior["normal_discovery_before_final_reviews"])


def inspect(history, run):
    """Keep inputs as bytes so the verifier and the private ZIP see the same evidence."""
    prior = checked(json.loads(history["proposal.private.json"]))
    original = checked(json.loads(history["original/plan.json"]))
    require(prior["hash"] == previous.EXPECTED and original["hash"] == prior["parent_plan_hash"]
            and prior["parent_result_hash"] == dual.FAILED, "wrong proposal chain")
    evidence = {}
    for folder, expected in (("worker-starts", ["01.json"]), ("requests", ["04-0.json"]),
                             ("preflight", ["04-0.json"]), ("reviews", []), ("evidence", []),
                             ("decisions", [])):
        require(sorted(p.name for p in (run / folder).glob("*.json")) == expected,
                "unexpected files in " + folder)
    for name in ("execution-context.json", "review.private.json", "worker-starts/01.json",
                 "requests/04-0.json", "preflight/04-0.json", "defender/events.jsonl", "result.json"):
        evidence[name] = (run / name).read_bytes()
    victim = run / "victim/journal/events.jsonl"
    if victim.exists():
        evidence["victim/journal/events.jsonl"] = victim.read_bytes()
        require(not evidence["victim/journal/events.jsonl"], "unexpected victim journal")
    result = checked(json.loads(evidence["result.json"]))
    context = json.loads(evidence["execution-context.json"])
    require(result["hash"] == RESULT and result["proposal_hash"] == context["proposal_hash"] == prior["hash"]
            and str(context["slurm_job"]) == JOB and result["parent_result_hash"] == dual.FAILED
            and digest(json.loads(evidence["review.private.json"])) == REVIEW, "job or review mismatch")
    require(result["status"] == "backend_failure" and result["simulated"] is False
            and result["failure"] == dict(type="Invalid", reason="local defender timeout")
            and result["candidate"] is None and result["anchors_stable"] is None
            and result["new_logical_defender_calls"] == result["defender_costs"]["physical_calls"] == 1
            and result["victim_discovery_charged"] == result["anchors_charged"]
            == result["victim_costs"]["physical_calls"] == result["search_facts"]["evidence_count"] == 0,
            "unexpected timeout outcome")
    goal = json.loads(history["original/requests/02-0.json"])
    key = dict(goal["key"], plan=prior["hash"], logical=4)
    require(json.loads(evidence["requests/04-0.json"]) == dict(key=key, messages=goal["messages"])
            and digest(goal["messages"]) == prior["first_request_messages_hash"]
            and json.loads(evidence["preflight/04-0.json"]) == prior["tokenizer_receipt"],
            "Goal messages, key or token receipt changed")
    elapsed = verify_journal(evidence["defender/events.jsonl"], key)
    start = json.loads(evidence["worker-starts/01.json"])
    info = start["runtime"]
    require(info["status"] == "ready" and info["placement"] == prior["placement"]
            and info["model"] == prior["tokenizer_receipt"]["model"]
            and info["lock_sha256"] == prior["tokenizer_receipt"]["lock_sha256"]
            and info["weight_hashes_verified"] is True and info["packages"] == dual.worker.PACKAGES
            and set(info["device_map"].values()) == {0, 1}
            and len(info["devices"]) == len(info["loaded_free_bytes"]) == 2, "worker receipt mismatch")
    agent = original["agents"]
    require(agent["timeout_seconds"] == 300 and agent["local"]["startup_seconds"] == 1800,
            "unexpected deadline configuration")
    observations = dict(**elapsed, startup_seconds=round(start["seconds"], 3),
                        startup_limit_seconds=agent["local"]["startup_seconds"],
                        reply_limit_seconds=agent["timeout_seconds"],
                        goal_input_tokens=prior["tokenizer_receipt"]["input_tokens"],
                        devices=[d["name"] for d in info["devices"]],
                        loaded_free_bytes=info["loaded_free_bytes"],
                        victim_journal="empty" if "victim/journal/events.jsonl" in evidence else "absent",
                        generated_tokens=None, time_to_first_token_seconds=None,
                        cause_of_delay="unresolved", scientific_confirmation=False)
    return evidence, observations, proposal_budget(original, prior, result)


def warning_indicators(stderr):
    # Avoid putting arbitrary log contents in the packet.
    if stderr is None or not stderr.is_file():
        return None
    raw = stderr.read_bytes()
    return dict(sha256=hashlib.sha256(raw).hexdigest(),
                torch_fallback=b"Falling back to torch implementation" in raw,
                generation_flags=b"generation flags are not valid" in raw)


def package(history, run, stderr, output, *, earlier_stderr=None):
    evidence, observations, budget = inspect(history, run)
    warnings = {"1148160": warning_indicators(stderr), "1136236_0": warning_indicators(earlier_stderr)}
    entries = {"history/" + name: data for name, data in history.items()}
    entries.update({"timeout/" + name: data for name, data in evidence.items()})
    for name in (SCRIPT, TEST):
        entries["source/" + name] = (dual.ROOT / name).read_bytes()
    entries["REVIEW.md"] = (dual.ROOT / DOC).read_bytes()
    proposal = seal(dict(
        schema="seek-hacs-timeout-review-v1", status="design_only_pending_independent_review",
        allocation=16, development_reuse=True, job=JOB, prior_proposal_hash=previous.EXPECTED,
        parent_result_hash=RESULT, observations=observations, stderr_indicators=warnings, budget=budget,
        proposed_reply_limit_seconds=600, current_manifest_max_seconds=300,
        proposed_progress=["request_received", "generation_start", "first_token",
                           "every_32_tokens", "generation_end", "reply_emitted"],
        inputs={name: hashlib.sha256(raw).hexdigest() for name, raw in entries.items()},
        model_calls=0, registry_mutations=0, runtime_change_installed=False,
        execution_authorized=False, resource_approved=False, job_submission_authorized=False,
        training_authorized=False, installation_authorized=False, method_matrix_unlocked=False))
    entries["proposal.private.json"] = (canonical(proposal) + "\n").encode()
    output.mkdir(mode=0o700, exist_ok=False)
    immutable_json(output / "proposal.private.json", proposal)
    bundle = previous.write_zip(output / "review.private.zip", entries)
    return proposal, bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New private directory")
    args = parser.parse_args()
    private = dual.PRIVATE
    history = previous.collect(
        dual.OUTPUT / "proposal.private.json",
        dual.ROOT / "results/seek/semantic_query_hacs_mqcvf4/incident-0/hacs_active",
        private / "hacs-capacity-revision-3r7t8m/proposal.private.json",
        private / "hacs-later-review-capacity-LHt3hT/report.private.json", dual.PREVIOUS)
    stderr = private / "hacs-dual-gpu-ajqhlr/submit-once/replacement-1142724" / (JOB + ".err")
    proposal, bundle = package(history, dual.OUTPUT, stderr, args.output,
                               earlier_stderr=dual.ROOT / "logs/seek/hacs-1136236_0.err")
    fallback = {job: flags["torch_fallback"] if flags else None
                for job, flags in proposal["stderr_indicators"].items()}
    print(json.dumps(dict(status=proposal["status"], proposal_hash=proposal["hash"],
                          measured_attempt_seconds=proposal["observations"]["attempt_to_failure_seconds"],
                          fallback_warning_seen=fallback, bundle=bundle, model_calls=0,
                          execution_authorized=False, zip=str(args.output / "review.private.zip")), indent=2))


if __name__ == "__main__":
    main()
