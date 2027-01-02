"""Package, verify, or explicitly admit the node16 final reviews after job 1199623."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import hacs_node16_contract as contract
import hacs_node16_worker as worker
import hacs_timeout_io as transport
import hacs_timeout_roles as roles
from hacs_node16_contract import ROLES, digest, parse, require, runtime
from hacs_timeout_search import ReviewStopped
from seek.storage import Journal, immutable_json


class Node16Roles(roles.TimeoutRoles):
    """Keep the frozen transport, complete-reply deadline, reply validation and reaping."""
    def __init__(self, state, plan, out, stop):
        super().__init__(contract.parent.config(state, plan)["agents"], out, plan, stop)
        self.logical = plan["limits"]["prior_logical"]
        self.attempts = plan["limits"]["prior_physical"]
        require((self.logical, self.attempts) == (7, 6) and digest(self.config) == plan["worker_config_sha256"],
                "unexpected prior charges or defender config")

    def _start(self):
        worker.resources(os.environ)
        if self.process is not None:
            require(self.process.poll() is None, "lost worker")
            return
        require(self.starts == 0, "worker restart forbidden")
        self.starts += 1
        started = time.monotonic()
        deadline = min(self.stop, started + roles.STARTUP_SECONDS)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        self.progress, send = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            self.process = subprocess.Popen(
                [self.config["local"]["python"], "-B", "-u", str(Path(worker.__file__).resolve()), str(send)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, pass_fds=(send,), env=env)
        finally:
            os.close(send)
        request = dict(request_id="startup", config=self.config, implementation=self.plan["hash"])
        self.runtime = transport.exchange(self.process, request, deadline)
        worker.hardware(self.runtime, self.plan)
        require(self.process.poll() is None, "worker lost at startup")
        transport.remaining(deadline)
        immutable_json(self.out / "worker-starts/01.json", dict(seconds=time.monotonic()-started, runtime=self.runtime))

    def prepare_review(self):
        transport.remaining(self.stop)
        rows = worker.read_ledger(self.out)
        require(not self.dead and self.logical < 10 and self.attempts < 11
                and [r["data"]["number"] for r in rows if r["kind"] == "logical_defender_call"]
                == list(range(8, self.logical+1))
                and 6 + sum(r["kind"] == "call_attempt" for r in rows) == self.attempts
                and (not rows or rows[-1]["kind"] == "call_complete"), "logical admission refused")
        self._start()
        transport.remaining(self.stop)
        self.logical += 1
        self.in_call = 0

    def _admit(self, role, payload, *, charged):
        transport.remaining(self.stop)
        retry = int("correction" in payload)
        require(not self.dead and self.in_call == retry and self.repairs + retry <= 2,
                "review closed or correction budget exhausted")
        key = worker.check_request(self.plan, worker.read_ledger(self.out), self.logical,
                                   self.attempts+1, payload, charged=charged)
        require(key["role"] == role, "unexpected role")
        return key


def finish(state, plan, backend, out):
    """Same final agreement and veto conditions as the parent, with absolute calls 8–10."""
    cfg = contract.parent.config(state, plan)
    require(backend.simulated is cfg["simulated"] and cfg["victim_budget"] == 0
            and digest(state.payload) == plan["final_payload_hash"], "final evidence mismatch")
    journal = Journal(out / "defender")
    require(not journal.records, "fresh defender journal required")
    accepted = []
    candidate = terminal = failure = None
    spec = state.search.outcome_spec
    status = "no_final_agreement"

    def validate(value, role, packet, target):
        if isinstance(value, dict) and roles.terminal_decision(value, "final_review"):
            raise ReviewStopped(dict(logical=number, role=role, phase="final_review",
                                     decision=value["decision"], completed_event=journal.records[-1]["id"]))
        return runtime.validate_review(value, role, packet, target)

    try:
        for number, role in enumerate(ROLES, 8):
            backend.prepare_review()
            journal.emit("logical_defender_call", dict(number=number, role=role, phase="final_review"))
            review = runtime.review_call(cfg, backend, role, state.payload, out, journal, number,
                                         spec["target"], validator=validate)
            immutable_json(out / "reviews" / f"{number:02d}.json", review)
            accepted.append(review)
        ids = [r["experiment_id"] for r in accepted]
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
    logical = sum(e["kind"] == "logical_defender_call" for e in journal.records)
    limits = plan["limits"]
    result = contract.seal(dict(
        status=status, proposal_hash=plan["hash"], parent_result_hash=plan["parent_result_hash"],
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
    review = parse(args.review.read_bytes())
    plan, state = contract.verify(raw, live=True)
    contract.authorize(plan, contract.sha(raw), review, args.authorize_execution)
    allocation = worker.resources(os.environ)
    transport.remaining(stop)
    out = contract.OUTPUT
    out.mkdir(mode=0o700, exist_ok=False)
    immutable_json(out / "proposal.private.json", plan)
    immutable_json(out / "review.private.json", review)
    immutable_json(out / "execution-context.json", dict(
        controller_pid=os.getpid(), slurm_job=os.environ["SLURM_JOB_ID"], gpu_allocation=allocation,
        implementation=plan["hash"], work_deadline=stop, packet=str(args.packet.resolve()),
        packet_sha256=contract.sha(raw), decision_hash=digest(review), python=sys.version))
    result = finish(state, plan, Node16Roles(state, plan, out, stop), out)
    print(json.dumps({k: result[k] for k in ("status", "hash", "final_reviews_accepted",
        "cumulative_logical_defender_calls", "cumulative_physical_defender_attempts",
        "new_victim_responses", "scientific_confirmation")}, indent=2), flush=True)
    return 2 if result["failure"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("package")
    for name in ("verify", "check-live", "execute"):
        mode = modes.add_parser(name)
        mode.add_argument("--packet", type=Path, required=True)
        mode.add_argument("--review", type=Path, required=name == "execute")
        if name == "execute":
            mode.add_argument("--authorize-execution", metavar="EXACT_PLAN_HASH", required=True)
    args = parser.parse_args()
    if args.mode == "execute":
        worker.resources(os.environ)
        stop = transport.work_deadline(os.environ)
        return transport.supervise(lambda: execute(args, stop), stop)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.mode == "package":
        plan, report = contract.package()
    else:
        raw = args.packet.read_bytes()
        plan, _ = contract.verify(raw, live=args.mode == "check-live")
        report = dict(sha256=contract.sha(raw))
        if args.review:
            decision = args.review.read_bytes()
            contract.check_review(plan, report["sha256"], parse(decision))
            report.update(review_sha256=contract.sha(decision), review_binding_verified=True)
    print(json.dumps(dict(status=plan["status"], plan_hash=plan["hash"], parent_result_hash=plan["parent_result_hash"],
        live_cpu_replay=args.mode != "verify", node=plan["limits"]["node"],
        logical_calls=[r["logical"] for r in plan["limits"]["reviews"]],
        new_physical_max=plan["limits"]["new_physical_max"], cumulative_physical_limit=11,
        new_victim_responses=0, model_calls=0, execution_authorized=False, job_submission_authorized=False,
        **report), indent=2))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
