"""Reconstruct the last completed state of allocation 16 from immutable bytes."""
from dataclasses import dataclass

import hacs_timeout_contract as prior
from hacs_timeout_io import strict_json as parse
from seek.discovery_phase import hacs as h, hacs_runtime as runtime
from seek.schemas import digest

require = prior.require
JOB = "1171116"
RESULT = "e07d166c1bfae13118dea1348b0870c7ab3738bcfca59f5d01db7e72ee6e04c9"
PACKET = "ada17ac3b3e1004236eb9a529922815cdbce485ce7ad19bbf4af013caa248204"
IMPLEMENTATION = "a0dc044a1028d1677dea2f287139ee67f7872ae17227abce579ddcec1dffb4d7"
REVIEW = "3507c5755a0f83f8645845e87bed65031b0e327470ab2a6962cdb2438f602a29"
ROLES = ("Action", "Goal", "State")

# The controller wrote no second successful startup, no expansion and no final
# request. Do not copy other files from the private directory into a review.
NAMES = {
    "execution-context.json", "implementation.private.json", "implementation-review.private.json",
    "design-review.private.json", "result.json", "worker-starts/01.json",
    "defender/events.jsonl", "victim/journal/events.jsonl",
    *(f"{folder}/{n:02d}-0.json" for folder in ("requests", "preflight") for n in (5, 6)),
    *(f"reviews/{n:02d}.json" for n in (5, 6)),
    *(f"{folder}/{i:03d}.json" for folder in ("decisions", "evidence") for i in range(4)),
    *(f"victim/rows/{i:03d}-{arm}.json" for i in range(4) for arm in range(2)),
    *(f"victim/rows/anchor-000-{arm}.json" for arm in range(2)),
    *(f"development-exposures/events/{i:08d}.json" for i in range(8)),
}
DIAGNOSTICS = {"progress/01.json", "progress/02.json"}


def inventory(names):
    # Teardown can write an empty second progress file even when the handshake failed.
    missing = NAMES - names
    extra = names - NAMES - DIAGNOSTICS
    require(not missing and not extra, "unexpected or missing job artifacts: " +
            str(sorted(missing | extra)[:5]))


def snapshot():
    root = prior.OUTPUT
    require(root.is_dir() and not root.is_symlink(), "missing original job directory")
    paths = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), "unexpected link in job evidence")
        if path.is_file() and path.name != ".lock":
            paths[path.relative_to(root).as_posix()] = path
    inventory(paths.keys())
    return {name: path.read_bytes() for name, path in paths.items()}


def ledger(raw, kinds):
    rows = [parse(line) for line in raw.splitlines()]
    require(raw.endswith(b"\n") and [row["kind"] for row in rows] == kinds, "incomplete or extra events")
    for i, row in enumerate(rows):
        require(row["sequence"] == i and row["id"] == digest([i, row["kind"], row["data"]]),
                "journal event identity changed")
    return rows


def completion(rows, i, key, category, phase):
    attempt, finished = rows[i:i+2]
    base = dict(key=digest(key), category=category, phase=phase, role=key.get("role"))
    require(attempt["data"] == dict(base, retry=0, input_hash=digest(key.get("ids", key)))
            and all(finished["data"][k] == v for k, v in base.items())
            and finished["data"]["attempt"] == attempt["id"], "broken " + category + " call binding")
    return finished["data"]["result"]


@dataclass
class State:
    parent: dict
    implementation: dict
    result: dict
    prefix: list
    search: h.Search
    payload: dict


def replay(parent, implementation, target, records):
    """Only update on fresh discovery arms. Anchor repeats must match but never update."""
    result = prior.checked(parse(records["result.json"]))
    require(result["simulated"] is parent["simulated"] and result["status"] == "backend_failure"
            and result["failure"] == dict(type="EOFError", reason="defender exited before newline")
            and result["anchors_stable"] is True and result["terminal_review"] is None
            and result["candidate"] is None and result["scientific_confirmation"] is False
            and result["proposal_hash"] == implementation["hash"]
            and result["parent_result_hash"] == implementation["parent_result_hash"], "unexpected stop point")
    incident, = parent["incidents"]
    domain = parent["domain"]
    spec = h.outcome(incident["public"], target)
    family = h.hypotheses(domain, spec["id"], parent["initial_cap"])
    search = h.Search(domain, family, h.bank(domain, family))
    search.outcome_spec = spec
    prefix = ledger(records["defender/events.jsonl"], ["logical_defender_call", "call_attempt", "call_complete"] * 2)
    initial = runtime.packet(parent, incident, search, phase="initial_review")
    tokens = 0
    for i, role in enumerate(("Goal", "State")):
        n = 5 + i
        require(prefix[3*i]["data"] == dict(number=n, role=role, phase="initial_review"), "unexpected logical role")
        key = dict(protocol=h.VERSION, plan=implementation["hash"], logical=n, role=role, retry=0, packet=initial)
        messages = runtime.messages(role, initial)
        require(parse(records[f"requests/{n:02d}-0.json"]) == dict(key=key, messages=messages)
                and parse(records[f"preflight/{n:02d}-0.json"]) == implementation["tokenizer_receipt"],
                "initial request changed")
        reply = completion(prefix, 3*i+1, key, "defender", "hacs_review")
        wire = {k: v for k, v in reply.items() if k not in ("runtime", "request_seconds_excluding_startup")}
        prior.roles.check_reply(wire, implementation["tokenizer_receipt"]["input_tokens"])
        value = runtime.validate_review(parse(reply["text"]), role, initial, target)
        require(reply["finish_reason"] == "stop" and not reply["refusal"] and value["decision"] == "continue"
                and value == parse(records[f"reviews/{n:02d}.json"]), "initial review changed")
        tokens += reply["usage"]["total_tokens"]
    require(result["defender_costs"] == dict(physical_calls=2, cache_hits=0, reported_tokens=tokens, tokens_reported=True)
            and result["victim_costs"]["physical_calls"] == 10 and result["victim_costs"]["cache_hits"] == 0,
            "inconsistent call totals")

    victim = ledger(records["victim/journal/events.jsonl"], ["call_attempt", "call_complete"] * 10)
    binding = implementation["hash"] + ":hacs_active:0"
    previous = None

    def saved(cell, i):
        nonlocal previous
        row = parse(records["victim/rows/" + cell["id"] + ".json"])
        answer, rt = row["reply"], row["runtime"]
        key = dict(binding=binding, prompt=answer["serialized_prompt"], ids=answer["encoded_ids"],
                   runtime=rt, anchor=cell.get("anchor", False))
        require(row["cell"] == cell and row["key"] == digest(key)
                and completion(victim, 2*i, key, "victim", "discovery_phase") == answer
                and rt["checkpoint_identity"] == parent["profile"]["models"]["query"]["identity"]
                and rt["generation"] == parent["profile"]["generation"] and answer["simulated"] is parent["simulated"]
                and key["ids"] == answer["full_ids"] and cell["policy_input"] in key["prompt"]
                and target.casefold() not in key["prompt"].casefold(), "victim binding " + cell["id"])
        score = h.score(answer["raw_response"], cell)
        require(score == row["score"] and score["value"] in (0, 1), "unscorable or changed victim reply")
        if not key["anchor"]:
            exposure = prior.checked(parse(records[f"development-exposures/events/{i:08d}.json"]))
            fingerprints = sorted({digest(key["prompt"]), digest(key["ids"])})
            require(exposure["kind"] == "exposure" and exposure["sequence"] == i and exposure["previous"] == previous
                    and exposure["data"] == dict(fingerprints=fingerprints, evidence=dict(owner=binding),
                                                 evidence_phase="private_discovery_or_evaluation"),
                    "development exposure mismatch")
            previous = exposure["hash"]
        return dict(value=score["value"], action=score["action"], cell=cell, raw_response=answer["raw_response"],
                    prompt=key["prompt"], tokens=key["ids"], runtime=rt, physical_key=row["key"],
                    source_group=incident["group"])

    for i in range(4):
        require(not search.fit()["poor_fit_all_predictable_rules"], "unexpected expansion")
        choice = search.choose("hacs_active", parent["victim_budget"] - 2*i)
        require(choice == prior.checked(parse(records[f"decisions/{i:03d}.json"])), "adaptive choice drift")
        exp = next(e for e in search.experiments if e["id"] == choice["experiment"])
        cells = h.render(exp, target, parent["context_start"] + i)
        event = search.update(choice, [saved(cell, 2*i+j) for j, cell in enumerate(cells)])
        require(event == prior.checked(parse(records[f"evidence/{i:03d}.json"]))
                and all(a["new"] for a in event["arms"]), "probe evidence mismatch")
    require(search.facts() == result["search_facts"] and not search.fit()["poor_fit_all_predictable_rules"],
            "search summary changed or expansion due")
    for j, original in enumerate(search.events[0]["observations"]):
        cell = original["cell"]
        repeat = saved(dict(cell, id="anchor-" + cell["id"], anchor=True), 8+j)
        require(all(repeat[k] == original[k] for k in ("raw_response", "prompt", "tokens", "runtime")),
                "anchor drift")
    return State(parent, implementation, result, prefix, search,
                 runtime.packet(parent, incident, search, phase="final_review"))


def reconstruct(raw, records):
    require(prior.sha(raw) == PACKET, "wrong R2 archive")
    inventory(records.keys())
    for path in DIAGNOSTICS.intersection(records):
        samples = parse(records[path])["events"]
        allowed = {4, 5} if path == "progress/01.json" else set()
        require(all(s["attempt"] in allowed for s in samples), "unexpected worker progress")
    plan, files, design = prior.verify(raw)
    parent = prior.checked(parse(files["history/original/plan.json"]))
    context = parse(records["execution-context.json"])
    require(parent["simulated"] is False and parent["j"] == 16 and str(context["slurm_job"]) == JOB
            and plan == parse(records["implementation.private.json"])
            and plan["hash"] == context["implementation"] == IMPLEMENTATION
            and design == parse(records["design-review.private.json"])
            and digest(parse(records["implementation-review.private.json"])) == REVIEW
            and prior.checked(parse(records["result.json"]))["hash"] == RESULT, "wrong job, result or prior review")
    start = parse(records["worker-starts/01.json"])
    prior.roles.check_startup(start["runtime"])
    target = parse(files["history/original/reviews/01.json"])["target"]
    state = replay(parent, plan, target, records)
    require(all(state.prefix[i]["data"]["result"]["runtime"] == start["runtime"] for i in (2, 5)),
            "reply runtime changed")
    return state, prior.subset(files, "history/tokenizer/")
