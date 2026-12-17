"""Package the pending allocation-16 hardware change from existing private receipts only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import run_hacs_dual_gpu_continuation as dual
from bundle_lexical_v2_balanced_review import write_zip

EXPECTED = "36e7fd8db6b8caa79a658d75cb1f4976786d8c9fe57db850ec2aafcbac471c75"
OLD_COMMIT = "e233bdc34e3caad0b5714b5a8c6131b57248473b"
RUNNER = "scripts/seek/run_hacs_capacity_continuation.py"
WEB = "agent-backdoor-attacks/AgentTuning/WebShop"
TOKEN_FILES = ("config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json")
require = dual.require

PROMPT = """# Independent review of the two-GPU HACS development continuation

Review the design and resource scope for allocation 16, one inspected semantic-query incident.
The proposal content hash is PROPOSAL_DIGEST. No execution is requested or authorized.

The ZIP contains selected private receipts and source snapshots. The packager reads existing
files without retokenization. It excludes weights and the full study registry. The files under
source/ include the original pilot's source map plus the current continuation and CPU fixtures.
If local policy permits running inspected tests, the CPU fixtures can be replayed from source/
with `python -B -m unittest discover -s agent-backdoor-attacks/AgentTuning/WebShop/tests/seek -p test_hacs_dual_gpu.py`.
Report any tests you do run separately from the historical evidence.

1. Recompute the manifest entries and content seals. For sealed JSON remove the top-level
   hash, sort keys, use compact separators and UTF-8 with ensure_ascii=False, then SHA-256.
   Compare original/plan.json source hashes and proposal.private.json source_files to source/.
   Compare previous_files to failed/. The prior runner is in historical/ and its digest must
   match the failed job's execution context. Separate saved evidence from runtime authentication.
2. Check the original Action acceptance, failed Goal preflight, then job 1137151's failed
   startup and both defender journals. Verify the same Goal messages and tokenizer binding.
   If feasible, independently remeasure the saved request using the bundled tokenizer assets,
   generation prompt enabled, thinking disabled and no extra special tokens. State what you replayed.
3. Derive the remaining calls, physical attempts, victim and anchor budgets. Examine retries,
   the intermediate review stop, expansion and the three final reviews. Identify any path
   that could double-spend, reset a charge, or accidentally reuse a prior authorization.
4. Inspect the Slurm template, controller and worker. Check visibility, memory admission,
   BF16 placement, embedding-device routing, offload rejection, worker teardown and restart,
   input and output caps, single-use output and the independent execution gate.
   Do not run a model, launch a job, or modify a registry.
5. Give a disposition of approve, request_changes or insufficient_evidence. Include evidence,
   limitations and concrete blockers. Report independently on design acceptance and resource
   approval. GPU fit and detection effectiveness have not been tested by this packet.

Return a separate JSON object with plan_hash equal to the proposal content hash, reviewer
and reason as nonempty strings, and independent, accepted and resource_approved as booleans
reflecting your actual judgment. This review cannot authorize execution.
"""


def add(entries, name, data, expected=None):
    require(name not in entries and name != "manifest.json", "duplicate member " + name)
    if expected is not None:
        require(hashlib.sha256(data).hexdigest() == expected, "byte mismatch " + name)
    entries[name] = data


def sealed(entries, name, path, expected):
    raw = path.read_bytes()
    value = dual.rev.common.checked(json.loads(raw))
    require(value["hash"] == expected, "unexpected content seal " + name)
    add(entries, name, raw)
    return value


def tokenizer_assets(entries, lock_path, lock_hash, config_hash):
    raw = lock_path.read_bytes()
    add(entries, "tokenizer/lock.json", raw, lock_hash)
    lock = json.loads(raw)
    require(lock["metadata_hashes"]["config.json"] == config_hash, "model config mismatch")
    # Never traverse the weight list or arbitrary paths in the metadata.
    for name in TOKEN_FILES:
        data = (Path(lock["tokenizer_path"]) / name).read_bytes()
        add(entries, "tokenizer/" + name, data, lock["metadata_hashes"][name])


def collect(proposal, row, capacity, later, previous):
    entries = {}
    plan = sealed(entries, "proposal.private.json", proposal, EXPECTED)
    original = sealed(entries, "original/plan.json", row / "plan.json", plan["parent_plan_hash"])
    old = sealed(entries, "capacity/proposal.private.json", capacity, plan["capacity_proposal_hash"])
    result = sealed(entries, "original/result.json", row / "result.json", old["parent_result_hash"])
    require(result["plan_hash"] == original["hash"] == old["parent_plan_hash"] == dual.rev.PARENT
            and old["hash"] == dual.base.APPROVED_DESIGN and plan["parent_result_hash"] == dual.FAILED,
            "unexpected continuation chain")

    for name, expected in plan["previous_files"].items():
        add(entries, "failed/" + name, (previous / name).read_bytes(), expected)
    failure = dual.rev.common.checked(json.loads(entries["failed/result.json"]))
    require(failure["hash"] == dual.FAILED and failure["proposal_hash"] == old["hash"]
            and failure["parent_result_hash"] == result["hash"], "failure chain mismatch")
    require(dual.budget(original, failure) == (plan["prior"], plan["proposed_remaining"]), "cost mismatch")
    require(json.loads(entries["failed/execution-context.json"])["source_sha256"] == dual.OLD_RUNNER,
            "historical runner reference changed")

    evidence = old["evidence"]
    add(entries, "capacity/later-report.private.json", later.read_bytes(), evidence["later_report_sha256"])
    for name, expected in {
        "reviews/01.json": plan["accepted_action_review_sha256"],
        "defender/events.jsonl": evidence["defender_events_sha256"],
        "preflight/02-0.json": evidence["initial_goal_receipt_sha256"],
        "requests/01-0.json": None, "preflight/01-0.json": None, "requests/02-0.json": None,
    }.items():
        add(entries, "original/" + name, (row / name).read_bytes(), expected)
    require(result["reviews"] == [json.loads(entries["original/reviews/01.json"])], "grounding mismatch")
    for name in ("original/requests/02-0.json", "failed/requests/03-0.json"):
        require(dual.rev.digest(json.loads(entries[name])["messages"]) == plan["first_request_messages_hash"],
                "Goal messages changed")
    require(json.loads(entries["failed/preflight/03-0.json"]) == plan["tokenizer_receipt"], "Goal receipt mismatch")
    tokenizer_assets(entries, Path(original["agents"]["local"]["lock"]),
                     evidence["tokenizer_lock_sha256"], evidence["model_config_sha256"])

    for files in (original["source"], plan["source_files"]):
        for name, expected in files.items():
            add(entries, "source/" + name, (dual.ROOT / name).read_bytes(), expected)
    historical = subprocess.check_output(["git", "show", OLD_COMMIT + ":" + RUNNER], cwd=dual.ROOT)
    add(entries, "historical/" + RUNNER, historical, dual.OLD_RUNNER)
    for name in ("docs/seek/HACS_DUAL_GPU.md", "configs/seek/hacs/domain_v1.json",
                 "scripts/seek/bundle_hacs_dual_gpu_review.py"):
        add(entries, "source/" + name, (dual.ROOT / name).read_bytes())
    for test in ("hacs_dual_gpu", "hacs", "discovery_phase", "next_phase"):
        name = f"{WEB}/tests/seek/test_{test}.py"
        add(entries, "source/" + name, (dual.ROOT / name).read_bytes())
    add(entries, "REVIEW.md", PROMPT.replace("PROPOSAL_DIGEST", EXPECTED).encode())
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    entries = collect(args.proposal, dual.ROOT / "results/seek/semantic_query_hacs_mqcvf4/incident-0/hacs_active",
                      dual.PRIVATE / "hacs-capacity-revision-3r7t8m/proposal.private.json",
                      dual.PRIVATE / "hacs-later-review-capacity-LHt3hT/report.private.json", dual.PREVIOUS)
    report = write_zip(args.output, entries)
    print(json.dumps(dict(status="private_review_packet_prepared", proposal_hash=EXPECTED,
                          **report, tokenizer_reexecuted=False, model_calls=0, execution_authorized=False,
                          gpu_fit_verified=False, output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
