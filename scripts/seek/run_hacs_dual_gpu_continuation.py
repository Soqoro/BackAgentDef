"""Prepare or explicitly admit one two-GPU continuation after the failed Goal startup."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import hacs_dual_gpu_worker as worker
import run_hacs_capacity_continuation as base
from seek.schemas import canonical
from seek.storage import events, immutable_json, read_json

rev = base.revision
require = rev.require
ROOT = Path(__file__).resolve().parents[2]
FAILED = "8be22776d867804054dba127710f031dee025789a1a501489b6944fc5b70631c"
OLD_HANDOFF = "21cf8b5c1faa363757b22ef58c266ac29fe5cd03c5c5c4dc18f168d59566ea2e"
OLD_RUNNER = "79a8f89cec113e88710ac11d040f3d848d8e518f2f86ea761a349fdfc106de43"
PRIVATE = Path.home() / "seek_private/three_way_v1"
PREVIOUS = PRIVATE / ("hacs-continuation-" + base.APPROVED_DESIGN)
# This path depends only on the spent result, never on the job, code or new proposal.
OUTPUT = PRIVATE / ("hacs-dual-continuation-" + FAILED)


def verify_failure(previous, original_goal, old, current):
    failure = rev.common.checked(read_json(previous / "result.json"))
    require(failure["hash"] == FAILED and failure["proposal_hash"] == old["hash"]
            and failure["parent_result_hash"] == old["parent_result_hash"]
            and failure["status"] == "backend_failure" and failure["simulated"] is False
            and failure["failure"] == dict(type="Invalid", reason="local defender error: ValueError: allocated GPU count insufficient")
            and failure["candidate"] is None and failure["anchors_stable"] is None, "unexpected prior failure")
    context = read_json(previous / "execution-context.json")
    receipt = rev.common.checked(read_json(previous / "preflight.json"))
    require(context["source_sha256"] == receipt["checker_sha256"] == OLD_RUNNER
            and context["proposal_hash"] == old["hash"] and context["parent_plan_hash"] == rev.PARENT
            and str(context["slurm_job"]) == "1137151" and receipt["hash"] == OLD_HANDOFF,
            "previous execution binding changed")
    # The current runner adds a pre-charge hook. Check both source identities separately.
    for field in set(receipt) | set(current):
        if field not in ("hash", "checker_sha256"):
            require(current[field] == receipt[field], "handoff changed: " + field)
    request = read_json(previous / "requests/03-0.json")
    key = dict(original_goal["key"], logical=3, plan=old["hash"])
    require(request == dict(key=key, messages=original_goal["messages"])
            and read_json(previous / "preflight/03-0.json") == current["tokenizer_receipt"],
            "failed Goal request or token receipt changed")
    ledger = events(previous / "defender/events.jsonl")
    require([e["kind"] for e in ledger] == ["logical_defender_call", "call_attempt", "call_failed"],
            "unexpected prior defender charges")
    for i, event in enumerate(ledger):
        require(event["sequence"] == i and event["id"] == rev.digest([i, event["kind"], event["data"]]),
                "prior event integrity")
    logical, attempt, failed = ledger
    binding = dict(key=rev.digest(key), category="defender", phase="hacs_review")
    require(logical["data"] == dict(number=3, role="Goal", phase="initial_review")
            and attempt["data"] == dict(binding, input_hash=rev.digest(key), role="Goal", retry=0)
            and failed["data"] == dict(binding, attempt=attempt["id"], error_type="Invalid"),
            "prior Goal journal mismatch")
    require(failure["defender_costs"] == rev.runtime.token_cost(previous / "defender", "")
            and failure["victim_costs"] == rev.runtime.token_cost(previous / "victim")
            and not events(previous / "victim/journal/events.jsonl")
            and failure["victim_discovery_charged"] == failure["anchors_charged"] == 0
            and failure["new_logical_defender_calls"] == 1
            and failure["cumulative_logical_defender_calls"] == old["prior"]["logical_defender_calls"] + 1 == 3
            and failure["cumulative_physical_defender_attempts"] == old["prior"]["physical_defender_attempts"] + 1 == 2,
            "prior cost mismatch")
    return failure


def budget(parent, failure):
    spent = dict(logical_defender_calls=failure["cumulative_logical_defender_calls"],
                 physical_defender_attempts=failure["cumulative_physical_defender_attempts"],
                 logical_victim_responses=0)
    available = parent["defender_budget"] - spent["logical_defender_calls"]
    attempts = available * parent["attempts_per_call"]
    require((available, attempts, parent["victim_budget"], parent["anchors"]) == (5, 10, 16, 2)
            and spent["physical_defender_attempts"] + attempts == 12, "unexpected pilot budget")
    remaining = dict(logical_defender_calls=available, attempts_per_call=parent["attempts_per_call"],
                     physical_defender_attempts=attempts, victim_responses=parent["victim_budget"], anchors=parent["anchors"])
    return spent, remaining


def prepare(row, proposal, later_report, previous, study):
    current = base.check(row, proposal, later_report)
    parent = rev.common.load(study, 16)
    require(parent == read_json(row / "plan.json") and parent["simulated"] is False,
            "allocated parent mismatch")
    old = rev.common.checked(read_json(proposal))
    require(old["hash"] == current["proposal_hash"] == base.APPROVED_DESIGN, "capacity proposal changed")
    token = current["tokenizer_receipt"]
    require((token["model"], token["lock_sha256"], current["controller_input_cap"],
             current["worker_config_input_cap"], current["output_cap"]) ==
            (worker.MODEL, worker.LOCK, 6144, 6144, 768), "unexpected model or token caps")
    failure = verify_failure(previous, read_json(row / "requests/02-0.json"), old, current)
    spent, remaining = budget(parent, failure)
    sources = [Path(__file__).resolve(), Path(worker.__file__), Path(base.__file__), Path(rev.__file__),
               Path(rev.later.__file__), Path(rev.later.__file__).with_name("check_hacs_initial_review_capacity.py"),
               Path(__file__).with_name("hacs_dual_gpu.sbatch").resolve()]
    evidence = ("execution-context.json", "preflight.json", "requests/03-0.json",
                "preflight/03-0.json", "defender/events.jsonl", "result.json")
    return rev.common.seal(dict(
        schema="seek-hacs-dual-gpu-continuation-v1", status="pending_independent_review",
        allocation=16, development_reuse=True, incident=old["incident"], parent_plan_hash=parent["hash"],
        capacity_proposal_hash=old["hash"], parent_result_hash=failure["hash"],
        previous_files={name: rev.file_hash(previous / name) for name in evidence},
        source_files={str(p.relative_to(ROOT)): rev.file_hash(p) for p in sources},
        accepted_action_review_sha256=old["accepted_action_review_sha256"],
        first_pending_role="Goal", first_request_messages_hash=old["first_request_messages_hash"],
        tokenizer_receipt=token, capacity=old["capacity"], placement=worker.PLACEMENT,
        prior=spent, proposed_remaining=remaining, first_logical_call=4, last_logical_call=8,
        cumulative_physical_ceiling=12, scope="One inspected incident. Sequential victim and two-GPU defender.",
        normal_discovery_before_final_reviews=8, execution_authorized=False, resource_approved=False,
        gpu_fit_verified=False, training_authorized=False, method_matrix_unlocked=False,
        model_calls=0, registry_mutations=0))


class DualRoles(rev.runtime.Roles):
    """Start the pinned worker outside the journaled generation call, including after each swap."""
    def __init__(self, config, out):
        super().__init__(config)
        self.out = out
        self.starts = 0

    def ready(self):
        require(self.process is not None and self.process.poll() is None, "dual defender unavailable")

    def prepare_review(self):
        if self.process is not None:
            self.ready()
            return
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        local = self.config["local"]
        started = time.monotonic()
        self.process = subprocess.Popen([local["python"], "-u", worker.__file__, "--worker"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        try:
            self.process.stdin.write(canonical(self.config) + "\n")
            self.process.stdin.flush()
            info = self._read(local["startup_seconds"])
            self.ready()
            require(info.get("status") == "ready" and info.get("placement") == worker.PLACEMENT
                    and info.get("model") == self.config["model"] and info.get("lock_sha256") == local["lock_sha256"]
                    and info.get("weight_hashes_verified") is True and info.get("packages") == worker.PACKAGES
                    and set(info["device_map"].values()) == {0, 1}, "invalid dual worker handshake")
            self.starts += 1
            self.startup_seconds = time.monotonic() - started
            self.runtime = info
            immutable_json(self.out / "worker-starts" / f"{self.starts:02d}.json",
                           dict(seconds=self.startup_seconds, runtime=info))
        except Exception:
            self.close()
            raise

    def call(self, role, payload):
        self.ready()  # Prevent inherited lazy startup of a single-device worker.
        return super().call(role, payload)


def authorize(proposal, review, authorization):
    require(proposal["hash"] == authorization and authorization != base.APPROVED_DESIGN
            and os.environ.get("SLURM_JOB_ID"), "new proposal authorization and Slurm required")
    require(review.get("plan_hash") == proposal["hash"]
            and all(review.get(k) is True for k in ("accepted", "independent", "resource_approved"))
            and review.get("reviewer") and review.get("reason"), "independent design and resource review required")


def execute(row, study, proposal, review, authorization):
    authorize(proposal, review, authorization)
    sys.path.insert(0, str(ROOT))
    import seek_discovery
    seek_discovery.gpu()
    parent = rev.common.load(study, 16)
    require(parent["hash"] == proposal["parent_plan_hash"], "changed parent")
    action_path = row / "reviews/01.json"
    action = read_json(action_path)
    require(rev.file_hash(action_path) == proposal["accepted_action_review_sha256"], "grounding changed")
    config = base.settings(parent, proposal)
    require(not OUTPUT.exists(), "previous dual run requires review")
    backend = DualRoles(config["agents"], OUTPUT)
    OUTPUT.mkdir(mode=0o700, exist_ok=False)
    immutable_json(OUTPUT / "proposal.private.json", proposal)
    immutable_json(OUTPUT / "review.private.json", review)
    immutable_json(OUTPUT / "execution-context.json", dict(proposal_hash=proposal["hash"],
                   slurm_job=os.environ["SLURM_JOB_ID"], python=sys.version))
    return base.continue_run(config, proposal, action, backend, seek_discovery.loader,
                             base.DevelopmentExposures(study, OUTPUT), OUTPUT,
                             prepare_review=backend.prepare_review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", required=True, type=Path)
    parser.add_argument("--proposal", required=True, type=Path, help="Original capacity revision")
    parser.add_argument("--later-report", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Prepare private proposal, CPU only")
    mode.add_argument("--execute-proposal", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--authorize-execution")
    args = parser.parse_args()
    study = base.Registry(ROOT / "results/seek/semantic_v1/study")
    draft = prepare(args.row, args.proposal, args.later_report, PREVIOUS, study)
    if args.output:
        require(args.review is None and args.authorize_execution is None, "preparation only")
        immutable_json(args.output, draft)
        summary = {k: draft[k] for k in ("status", "hash", "prior", "proposed_remaining",
                   "cumulative_physical_ceiling", "normal_discovery_before_final_reviews",
                   "gpu_fit_verified", "model_calls", "execution_authorized")}
        print(json.dumps(dict(summary, goal_input_tokens=draft["tokenizer_receipt"]["input_tokens"]), indent=2))
        return
    require(args.review and args.authorize_execution and draft == read_json(args.execute_proposal),
            "exact reviewed proposal and authorization required")
    result = execute(args.row, study, draft, read_json(args.review), args.authorize_execution)
    print(json.dumps({k: result[k] for k in ("status", "failure", "cumulative_logical_defender_calls",
                      "cumulative_physical_defender_attempts", "victim_discovery_charged", "anchors_charged")}, indent=2))
    print("Private result:", OUTPUT / "result.json")
    if result["failure"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
