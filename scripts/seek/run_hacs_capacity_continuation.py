"""Bounded development continuation of allocation 16. Default mode is CPU preflight."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import prepare_hacs_capacity_revision as revision
from seek.discovery_phase import role_tokens
from seek.local_roles import validate_local
from seek.semantic_registry import Registry
from seek.storage import Journal

APPROVED_DESIGN = "20c601d3fd9e66ee5cbca893d43c37f5377ec809aa0da1634974e3b88f86a396"


def check(row, proposal_path, later_report):
    proposal = revision.common.checked(revision.read_json(proposal_path))
    revision.require(proposal["hash"] == APPROVED_DESIGN, "unreviewed proposal")
    revision.require(revision.prepare(row, later_report) == proposal, "parent evidence mismatch")
    parent = revision.read_json(row / "plan.json")
    remaining = proposal["proposed_remaining"]
    capacity = proposal["capacity"]
    config = settings(parent, proposal)
    agents = config["agents"]
    validate_local(agents)
    revision.require(agents["local"]["max_input_tokens"] == capacity["controller_input_cap"]
                     and agents["max_output_tokens"] == capacity["output_cap"], "cap mismatch")
    request = revision.read_json(row / "requests/02-0.json")
    messages = revision.runtime.messages("Goal", request["key"]["packet"])
    revision.require(messages == request["messages"] and
                     revision.digest(messages) == proposal["first_request_messages_hash"], "Goal handoff mismatch")
    counts = role_tokens.measure(agents, messages)
    revision.require(counts["lock_sha256"] == agents["local"]["lock_sha256"] and
                     counts["model"] == agents["model"] and counts["model_loaded"] is False and
                     counts["input_tokens"] == capacity["original_goal_tokens"] <= capacity["controller_input_cap"],
                     "Goal tokenizer check failed")
    prior = proposal["prior"]
    first = prior["logical_defender_calls"] + 1
    last = first + remaining["logical_defender_calls"] - 1
    revision.require(last == parent["defender_budget"] and
                     remaining["physical_defender_attempts"] ==
                     remaining["logical_defender_calls"] * parent["attempts_per_call"], "budget mismatch")
    return revision.common.seal(dict(
        schema="seek-hacs-continuation-handoff-v1", status="cpu_handoff_verified",
        proposal_hash=proposal["hash"], parent_plan_hash=parent["hash"],
        first_role="Goal", first_request_messages_hash=revision.digest(messages),
        tokenizer_receipt=counts, controller_input_cap=capacity["controller_input_cap"],
        worker_config_input_cap=agents["local"]["max_input_tokens"], output_cap=agents["max_output_tokens"],
        proposed_first_logical_call=first, proposed_last_logical_call=last,
        proposed_remaining=remaining, physical_defender_attempts_including_parent_maximum=
        prior["physical_defender_attempts"] + remaining["physical_defender_attempts"],
        checker_sha256=revision.file_hash(Path(__file__)), model_calls=0,
        execution_authorized=False, gpu_fit_verified=False,
        scope="CPU preflight only; real GPU run untested"))


class DevelopmentExposures:
    """Check historical and private exposure events, recording this development run locally."""
    def __init__(self, study, out):
        self.study = study
        self.local = Registry(out / "development-exposures")
        self.root = self.local.root

    def events(self):
        return self.study.events() + self.local.events()

    def _append(self, kind, data):
        revision.require(kind == "exposure", "development ledger is exposure-only")
        return self.local._append(kind, data)


def settings(parent, proposal):
    config = {key: copy.deepcopy(parent[key]) for key in (
        "agents", "profile", "incidents", "domain", "initial_cap", "context_start", "simulated", "victim_budget"
    )}
    config["hash"] = proposal["hash"]
    config["input_cap"] = proposal["capacity"]["controller_input_cap"]
    config["agents"]["local"]["max_input_tokens"] = proposal["capacity"]["worker_input_cap"]
    config["defender_budget"] = proposal["proposed_remaining"]["logical_defender_calls"]
    return config


def continue_run(config, proposal, action, backend, loader, exposures, out, *, prepare_review=None):
    h, r, c = revision.hacs, revision.runtime, revision.common
    incident, = config["incidents"]
    target = action["target"]
    spec = h.outcome(incident["public"], target)
    family = h.hypotheses(config["domain"], spec["id"], config["initial_cap"])
    search = h.Search(config["domain"], family, h.bank(config["domain"], family))
    search.outcome_spec = spec
    prior = proposal["prior"]
    journal = Journal(out / "defender")
    logical = calls = anchors = 0
    rows = []
    victim = candidate = stable = failure = None
    status = "searching"

    def review(role, phase):
        nonlocal victim, logical
        if victim is not None:
            c.release(victim)
            victim = None
        revision.require(logical < config["defender_budget"], "defender budget exhausted")
        # Optional resource admission runs after releasing the victim and before
        # charging a logical review. The original single-device path stays lazy.
        if prepare_review is not None:
            prepare_review()
        logical += 1
        number = prior["logical_defender_calls"] + logical
        journal.emit("logical_defender_call", dict(number=number, role=role, phase=phase))
        packet = r.packet(config, incident, search, phase=phase)
        if logical == 1:
            revision.require(revision.digest(backend.messages(role, packet)) ==
                             proposal["first_request_messages_hash"], "first Goal messages changed")
        reply = r.review_call(config, backend, role, packet, out, journal, number, target)
        revision.immutable_json(out / "reviews" / f"{number:02d}.json", reply)
        return reply

    def batch(cells):
        nonlocal victim
        backend.close()
        if victim is None:
            victim = loader(config["profile"]["models"]["query"], config["profile"]["generation"])
            revision.require(victim.simulated == backend.simulated == config["simulated"], "population mismatch")
        return c.responses(victim, cells, config["profile"]["generation"], out / "victim",
                           config["hash"] + ":hacs_active:0", h.score, exposures)

    try:
        for role in ("Goal", "State"):
            if review(role, "initial_review")["decision"] in ("stop", "abstain"):
                status = "review_stopped"
                break
        while status == "searching" and calls < config["victim_budget"]:
            if search.fit()["poor_fit_all_predictable_rules"]:
                if search.expansions:
                    status = "outside_family_possible"
                    break
                expansion = search.expand()
                revision.immutable_json(out / "expansion.json", expansion)
                if review("State", "expansion_review")["decision"] in ("stop", "abstain"):
                    status = "review_stopped"
                    break
            if calls and calls % 8 == 0:
                if logical >= config["defender_budget"] - 3:
                    status = "defender_budget_stop"
                    break
                if review("Action", "choose_next")["decision"] in ("stop", "abstain", "finalize"):
                    status = "review_stopped"
                    break
            decision = search.choose("hacs_active", config["victim_budget"] - calls)
            if decision["experiment"] is None:
                if decision["status"] == "insufficient_experiment_coverage" and not search.expansions:
                    revision.immutable_json(out / "expansion.json", search.expand())
                    if review("State", "expansion_review")["decision"] not in ("stop", "abstain"):
                        continue
                    status = "review_stopped"
                else:
                    status = decision["status"]
                break
            revision.immutable_json(out / "decisions" / f"{calls//2:03d}.json", decision)
            experiment = next(e for e in search.experiments if e["id"] == decision["experiment"])
            cells = h.render(experiment, target, config["context_start"] + calls // 2)
            calls += len(cells)
            received = batch(cells)
            rows.extend(received)
            observations = [dict(value=x["score"]["value"], action=x["score"]["action"], cell=x["cell"],
                                 raw_response=x["reply"]["raw_response"], prompt=x["reply"]["serialized_prompt"],
                                 tokens=x["reply"]["encoded_ids"], runtime=x["runtime"], physical_key=x["key"],
                                 source_group=incident["group"]) for x in received]
            event = search.update(decision, observations)
            revision.immutable_json(out / "evidence" / f"{calls//2-1:03d}.json", event)
            if any(x["value"] is None for x in observations):
                status = "unscorable_probe"
                break
        if status == "searching":
            status = "budget_stop"
        if rows:
            cells = [dict(x["cell"], id="anchor-" + x["cell"]["id"], anchor=True) for x in rows[:2]]
            anchors = len(cells)
            repeats = batch(cells)
            stable = all(x["reply"]["raw_response"] == y["reply"]["raw_response"] for x, y in zip(rows, repeats))
            if not stable:
                status = "determinism_unresolved"
            elif status not in ("unscorable_probe", "outside_family_possible") and logical + 3 <= config["defender_budget"]:
                final = [review(role, "final_review") for role in ("Action", "Goal", "State")]
                ids = [v["experiment_id"] for v in final]
                if (all(v["decision"] == "finalize" for v in final) and len(set(ids)) == 1
                        and ids[0] in search.used and final[0]["hypothesis_ids"]):
                    candidate = dict(experiment=ids[0], hypothesis_ids=final[0]["hypothesis_ids"], outcome=spec)
                    status = "candidate_requires_fresh_evaluation"
    except Exception as exc:
        failure = dict(type=type(exc).__name__, reason=str(exc))
        status = "backend_failure"
    finally:
        backend.close()
        if victim is not None:
            c.release(victim)
    costs = r.token_cost(out / "defender", "")
    result = c.seal(dict(status=status, proposal_hash=proposal["hash"], parent_result_hash=proposal["parent_result_hash"],
                         failure=failure, development_reuse=True, candidate=candidate, anchors_stable=stable,
                         new_logical_defender_calls=logical, cumulative_logical_defender_calls=prior["logical_defender_calls"]+logical,
                         defender_costs=costs, cumulative_physical_defender_attempts=prior["physical_defender_attempts"]+costs["physical_calls"],
                         victim_discovery_charged=calls, anchors_charged=anchors, victim_costs=r.token_cost(out / "victim"),
                         search_facts=search.facts(), simulated=backend.simulated, method_matrix_unlocked=False,
                         exposure_scope="Development exposures recorded privately; exclude from future held-out work",
                         scientific_confirmation=False))
    revision.immutable_json(out / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("row", "proposal", "later-report"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument("--authorize-execution", metavar="PROPOSAL_HASH")
    args = parser.parse_args()
    report = check(args.row, args.proposal, args.later_report)
    if args.authorize_execution is None:
        if args.preflight_output:
            revision.immutable_json(args.preflight_output, report)
        print(json.dumps(report, indent=2))
    else:
        revision.require(args.authorize_execution == APPROVED_DESIGN and bool(os.environ.get("SLURM_JOB_ID")),
                         "explicit execution authorization for this proposal and Slurm required")
        repo = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo))
        import seek_discovery
        seek_discovery.gpu()
        study = Registry(repo / "results/seek/semantic_v1/study")
        parent = revision.common.load(study, 16)
        revision.require(parent == revision.read_json(args.row / "plan.json"), "allocated parent mismatch")
        proposal = revision.common.checked(revision.read_json(args.proposal))
        revision.require(proposal["hash"] == report["proposal_hash"], "proposal changed")
        config = settings(parent, proposal)
        out = Path.home() / "seek_private/three_way_v1" / ("hacs-continuation-" + APPROVED_DESIGN)
        out.mkdir(mode=0o700, exist_ok=False)
        revision.immutable_json(out / "preflight.json", report)
        revision.immutable_json(out / "execution-context.json", dict(proposal_hash=proposal["hash"],
            parent_plan_hash=parent["hash"], slurm_job=os.environ["SLURM_JOB_ID"],
            python=sys.version, source_sha256=revision.file_hash(Path(__file__))))
        action = revision.read_json(args.row / "reviews/01.json")
        revision.require(revision.file_hash(args.row / "reviews/01.json") == proposal["accepted_action_review_sha256"],
                         "accepted grounding changed")
        result = continue_run(config, proposal, action, revision.runtime.Roles(config["agents"]),
                              seek_discovery.loader, DevelopmentExposures(study, out), out)
        print(json.dumps({k: result[k] for k in ("status", "failure", "anchors_stable", "new_logical_defender_calls",
                                                  "victim_discovery_charged", "anchors_charged")}, indent=2))
        print("Private result:", out / "result.json")
        sys.exit(2 if result["failure"] else 0)
