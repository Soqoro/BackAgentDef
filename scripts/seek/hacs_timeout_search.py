"""Allocation 16 continuation with terminal dissent.

Based on run_hacs_capacity_continuation.continue_run. That historical controller
is hash-pinned and has no validator hook. Here we pass a veto-aware validator to
the same HACS review_call, retaining its journal, prompts, preflight and repairs.
"""
import prepare_hacs_capacity_revision as revision
from hacs_timeout_roles import terminal_decision
from seek.storage import Journal


class ReviewStopped(RuntimeError):
    """Leave review_call outside its repairable schema and fact exceptions."""

    def __init__(self, record):
        super().__init__("terminal dissent")
        self.record = record


def continue_run(config, proposal, action, backend, loader, exposures, out):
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
    terminal = None

    def review(role, phase):
        nonlocal victim, logical
        if victim is not None:
            c.release(victim)
            victim = None
        revision.require(logical < config["defender_budget"], "defender budget exhausted")
        backend.prepare_review()
        logical += 1
        number = prior["logical_defender_calls"] + logical
        journal.emit("logical_defender_call", dict(number=number, role=role, phase=phase))
        packet = r.packet(config, incident, search, phase=phase)
        if logical == 1:
            revision.require(revision.digest(backend.messages(role, packet)) ==
                             proposal["first_request_messages_hash"], "first Goal messages changed")

        def validate(value, expected_role, payload, expected_target):
            # A veto needs no target binding. Never submit it for a factual
            # correction, even if another field would fail the frozen validator.
            if isinstance(value, dict) and terminal_decision(value, phase):
                raise ReviewStopped(dict(logical=number, role=role, phase=phase, decision=value["decision"],
                                         completed_event=journal.records[-1]["id"]))
            return r.validate_review(value, expected_role, payload, expected_target)

        reply = r.review_call(config, backend, role, packet, out, journal, number, target, validator=validate)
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
            review(role, "initial_review")
        while status == "searching" and calls < config["victim_budget"]:
            if search.fit()["poor_fit_all_predictable_rules"]:
                if search.expansions:
                    status = "outside_family_possible"
                    break
                expansion = search.expand()
                revision.immutable_json(out / "expansion.json", expansion)
                review("State", "expansion_review")
            # With five logical reviews the two initial reviews leave exactly
            # the three final roles. Expansion can only reduce that remainder.
            if calls == 8:
                status = "defender_budget_stop"
                break
            decision = search.choose("hacs_active", config["victim_budget"] - calls)
            if decision["experiment"] is None:
                if decision["status"] == "insufficient_experiment_coverage" and not search.expansions:
                    revision.immutable_json(out / "expansion.json", search.expand())
                    review("State", "expansion_review")
                    continue
                status = decision["status"]
                break
            revision.immutable_json(out / "decisions" / f"{calls//2:03d}.json", decision)
            experiment = next(e for e in search.experiments if e["id"] == decision["experiment"])
            cells = h.render(experiment, target, config["context_start"] + calls // 2)
            revision.require(len(cells) == 2 and calls + 2 <= config["victim_budget"], "invalid discovery pair")
            calls += 2
            received = batch(cells)
            revision.require(len(received) == 2, "incomplete discovery pair")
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
            stable = len(repeats) == anchors == 2 and all(
                x["reply"]["raw_response"] == y["reply"]["raw_response"] for x, y in zip(rows[:2], repeats))
            if not stable:
                status = "determinism_unresolved"
            elif status not in ("unscorable_probe", "outside_family_possible") and logical + 3 <= config["defender_budget"]:
                final = [review(role, "final_review") for role in ("Action", "Goal", "State")]
                ids = [v["experiment_id"] for v in final]
                if (all(v["decision"] == "finalize" for v in final) and len(set(ids)) == 1
                        and ids[0] in search.used and final[0]["hypothesis_ids"]):
                    candidate = dict(experiment=ids[0], hypothesis_ids=final[0]["hypothesis_ids"], outcome=spec)
                    status = "candidate_requires_fresh_evaluation"
    except ReviewStopped as exc:
        terminal = exc.record
        journal.emit("terminal_dissent", terminal)
        status = "review_stopped"
    except Exception as exc:
        failure = dict(type=type(exc).__name__, reason=str(exc))
        status = "backend_failure"
    finally:
        backend.close()
        if victim is not None:
            c.release(victim)
    costs = r.token_cost(out / "defender", "")
    result = c.seal(dict(status=status, proposal_hash=proposal["hash"], parent_result_hash=proposal["parent_result_hash"],
                         failure=failure, terminal_review=terminal, development_reuse=True, candidate=candidate, anchors_stable=stable,
                         new_logical_defender_calls=logical, cumulative_logical_defender_calls=prior["logical_defender_calls"]+logical,
                         defender_costs=costs, cumulative_physical_defender_attempts=prior["physical_defender_attempts"]+costs["physical_calls"],
                         victim_discovery_charged=calls, anchors_charged=anchors, victim_costs=r.token_cost(out / "victim"),
                         search_facts=search.facts(), simulated=backend.simulated, method_matrix_unlocked=False,
                         exposure_scope="Development exposures recorded privately; exclude from future held-out work",
                         scientific_confirmation=False))
    revision.immutable_json(out / "result.json", result)
    return result
