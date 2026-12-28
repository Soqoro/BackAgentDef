"""Allocation 16. Package and verify offline, or perform only the separately authorized final roles."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import hacs_final_contract as contract
import hacs_timeout_io as transport
import hacs_timeout_roles as roles
from hacs_final_evidence import ROLES, require, runtime
from hacs_timeout_search import ReviewStopped
from seek.schemas import digest
from seek.storage import Journal, immutable_json


class FinalRoles(roles.TimeoutRoles):
    """Reuse R2's complete transport, repair and budget checks with an immutable prefix."""
    def __init__(self, state, proposal, out, stop):
        super().__init__(contract.config(state, proposal)["agents"], out, proposal, stop)
        self.prefix = state.prefix
        self.logical = proposal["limits"]["prior_logical"]
        self.attempts = proposal["limits"]["prior_physical"]
        require(digest(self.config) == proposal["worker_config_sha256"], "worker configuration changed")

    def _ledger(self):
        # The two verified R2 reviews count toward admission. Each file retains
        # its own zero-based event IDs. No historical event is re-journaled.
        return self.prefix + super()._ledger()

    def _admit(self, role, payload, *, charged):
        require(7 <= self.logical <= 9 and role == ROLES[self.logical-7]
                and self.attempts < self.plan["limits"]["cumulative_physical_limit"]
                and digest({k: v for k, v in payload.items() if k != "correction"}) == self.plan["final_payload_hash"],
                "unexpected final role, packet or attempt")
        return super()._admit(role, payload, charged=charged)

    def _start(self):
        if self.process is not None:
            require(self.process.poll() is None, "lost final worker")
            return
        require(self.starts == 0, "worker restart forbidden")
        roles.resources(os.environ)
        started = time.monotonic()
        deadline = min(self.stop, started + roles.STARTUP_SECONDS)
        self.starts += 1
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        self.progress, send = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            self.process = subprocess.Popen(
                [self.config["local"]["python"], "-B", "-u", str(Path(__file__).with_name("hacs_final_worker.py")), str(send)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, pass_fds=(send,), env=env)
        finally:
            os.close(send)
        request = dict(request_id="startup", config=self.config, implementation=self.plan["hash"])
        self.runtime = transport.exchange(self.process, request, deadline)
        roles.check_startup(self.runtime)
        require(self.process.poll() is None, "final worker exited at startup")
        transport.remaining(deadline)
        immutable_json(self.out / "worker-starts/01.json", dict(seconds=time.monotonic()-started, runtime=self.runtime))


def finish(state, proposal, backend, out):
    """The only possible requests are the three final roles and their ordinary corrections."""
    cfg = contract.config(state, proposal)
    require(backend.simulated is cfg["simulated"] and cfg["victim_budget"] == 0
            and digest(state.payload) == proposal["final_payload_hash"], "final state mismatch")
    journal = Journal(out / "defender")
    require(not journal.records, "fresh final journal required")
    accepted = []
    terminal = failure = candidate = None
    status = "no_final_agreement"
    spec = state.search.outcome_spec

    def validate(value, expected_role, payload, target):
        if isinstance(value, dict) and roles.terminal_decision(value, "final_review"):
            raise ReviewStopped(dict(logical=number, role=expected_role, phase="final_review",
                                     decision=value["decision"], completed_event=journal.records[-1]["id"]))
        return runtime.validate_review(value, expected_role, payload, target)

    try:
        for number, role in enumerate(ROLES, 7):
            backend.prepare_review()
            journal.emit("logical_defender_call", dict(number=number, role=role, phase="final_review"))
            review = runtime.review_call(cfg, backend, role, state.payload, out, journal, number,
                                         spec["target"], validator=validate)
            immutable_json(out / "reviews" / f"{number:02d}.json", review)
            accepted.append(review)
        ids = [r["experiment_id"] for r in accepted]
        # Exactly the R2 gate. Hypothesis IDs come from Action, not a local fit ranking.
        if (all(r["decision"] == "finalize" for r in accepted) and len(set(ids)) == 1
                and ids[0] in state.search.used and accepted[0]["hypothesis_ids"]):
            candidate = dict(experiment=ids[0], hypothesis_ids=accepted[0]["hypothesis_ids"], outcome=spec)
            status = "candidate_requires_fresh_evaluation"
    except ReviewStopped as exc:
        terminal = exc.record
        journal.emit("terminal_dissent", terminal)
        status = "review_stopped"
    except Exception as exc:
        status = "backend_failure"
        failure = dict(type=type(exc).__name__, reason=str(exc))
    finally:
        backend.close()
    costs = runtime.token_cost(out / "defender", "")
    logical = sum(event["kind"] == "logical_defender_call" for event in journal.records)
    limits = proposal["limits"]
    result = contract.seal(dict(
        status=status, proposal_hash=proposal["hash"], parent_result_hash=state.result["hash"],
        final_reviews_accepted=len(accepted), failure=failure, terminal_review=terminal, candidate=candidate,
        new_logical_defender_calls=logical, new_physical_defender_attempts=costs["physical_calls"],
        cumulative_logical_defender_calls=limits["prior_logical"]+logical,
        cumulative_physical_defender_attempts=limits["prior_physical"]+costs["physical_calls"],
        defender_costs=costs, new_victim_responses=0, new_anchors=0, prior_anchors_stable=True,
        prior_discovery=limits["prior_discovery"], prior_anchors=limits["prior_anchors"],
        development_reuse=True, simulated=backend.simulated, registry_mutations=0,
        scientific_confirmation=False, method_matrix_unlocked=False))
    immutable_json(out / "result.json", result)
    return result


def execute(args, stop):
    raw = args.packet.read_bytes()
    review = transport.strict_json(args.review.read_bytes())
    proposal, state = contract.verify(raw)
    contract.authorize(proposal, contract.sha(raw), review, args.authorize_execution)
    contract.live_check(state, proposal, contract.subset(contract.archive(raw), "job/"))
    allocation = roles.resources(os.environ)
    transport.remaining(stop)
    out = contract.OUTPUT
    out.mkdir(mode=0o700, exist_ok=False)
    immutable_json(out / "proposal.private.json", proposal)
    immutable_json(out / "review.private.json", review)
    immutable_json(out / "execution-context.json", dict(
        controller_pid=os.getpid(), slurm_job=os.environ["SLURM_JOB_ID"], gpu_allocation=allocation,
        implementation=args.authorize_execution, work_deadline=stop, packet=str(args.packet.resolve()),
        packet_sha256=contract.sha(raw), decision_hash=digest(review), python=sys.version))
    backend = FinalRoles(state, proposal, out, stop)
    result = finish(state, proposal, backend, out)
    print(json.dumps({k: result[k] for k in ("status", "hash", "final_reviews_accepted",
        "cumulative_logical_defender_calls", "cumulative_physical_defender_attempts",
        "new_victim_responses", "scientific_confirmation")}, indent=2), flush=True)
    return 2 if result["failure"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("package").add_argument("--output", required=True, type=Path)
    for name in ("verify", "check-live", "execute"):
        mode = modes.add_parser(name)
        mode.add_argument("--packet", type=Path, required=True)
    mode.add_argument("--review", type=Path, required=True)
    mode.add_argument("--authorize-execution", required=True, metavar="EXACT_PROPOSAL_HASH")
    args = parser.parse_args()
    if args.mode == "execute":
        roles.resources(os.environ)
        stop = transport.work_deadline(os.environ)
        return transport.supervise(lambda: execute(args, stop), stop)
    if args.mode == "package":
        plan, report = contract.package(args.output)
    else:
        raw = args.packet.read_bytes()
        plan, _ = contract.verify(raw, live=args.mode == "check-live")
        report = dict(sha256=contract.sha(raw))
    print(json.dumps(dict(status=plan["status"], plan_hash=plan["hash"], parent_result_hash=plan["parent_result_hash"],
        live_cpu_replay=args.mode != "verify",
        first_inputs={m["role"]: m["input_tokens"] for m in plan["measured_inputs"] if m["correction"] is None},
        largest_measured_input=max(m["input_tokens"] for m in plan["measured_inputs"]),
        new_logical=plan["limits"]["new_logical"], new_physical_max=plan["limits"]["new_physical_max"],
        new_victim_responses=0, model_calls=0, execution_authorized=False, job_submission_authorized=False,
        **report), indent=2))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
