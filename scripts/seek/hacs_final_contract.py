"""Private, independently replayable packet for three final reviews of job 1171116."""
import os
from pathlib import Path
import subprocess
import sys

import hacs_final_evidence as evidence
from hacs_timeout_contract import dual, archive, subset, encode, sha, seal, checked, require
from hacs_timeout_io import strict_json as parse
from seek.discovery_phase import common, hacs_runtime as runtime
from seek.schemas import digest
from seek.storage import immutable_json

prior = evidence.prior
R2 = dual.PRIVATE / "hacs-timeout-implementation-16-r2.private.zip"
OUTPUT = dual.PRIVATE / ("hacs-final-reviews-" + evidence.RESULT)
DOC = "docs/seek/HACS_FINAL_REVIEWS.md"
TEST = prior.WEB + "/tests/seek/test_hacs_final_reviews.py"
SOURCES = (DOC, TEST, "scripts/seek/hacs_final_evidence.py", "scripts/seek/hacs_final_contract.py",
           "scripts/seek/run_hacs_final_reviews.py", "scripts/seek/hacs_final_worker.py")
REPAIRS = ("review_schema", "observed_json_array_required", "observed_facts_mismatch")
REVIEW_SCHEMA = "independent_hacs_final_reviews_v1"


def limits(result, previous):
    old = previous["limits"]
    logical, physical = result["cumulative_logical_defender_calls"], result["cumulative_physical_defender_attempts"]
    remaining = old["logical_defender_cumulative_limit"] - logical
    maximum = remaining * old["attempts_per_logical_call"]
    require((logical, physical, remaining, maximum, result["victim_discovery_charged"], result["anchors_charged"])
            == (6, 5, 3, 6, 8, 2) and physical + maximum <= old["physical_defender_cumulative_limit"]
            and remaining <= old["maximum_additional_repairs"], "inconsistent cumulative limits")
    carry = ("nodes", "tasks", "gpus", "cpu_cores", "host_memory_gib", "job_wall_limit_seconds",
             "startup_limit_seconds", "absolute_response_deadline_seconds", "input_token_limit",
             "output_token_limit", "attempts_per_logical_call", "transport_retries")
    return dict({k: old[k] for k in carry}, partition="RTXA6Kq", worker_starts=1,
                prior_logical=logical, prior_physical=physical,
                prior_discovery=result["victim_discovery_charged"], prior_anchors=result["anchors_charged"],
                reviews=[dict(logical=logical+i, role=role) for i, role in enumerate(evidence.ROLES, 1)],
                new_logical=remaining, new_physical_max=maximum, cumulative_logical_limit=logical+remaining,
                cumulative_physical_limit=physical+maximum, new_victim_responses=0, new_anchors=0,
                expansions=0, evaluations=0)


def token_counter(assets):
    """Render from the archived, locked files. No tokenizer download or model imports."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer
    require(sha(assets["lock.json"]) == dual.worker.LOCK, "tokenizer lock changed")
    hashes = parse(assets["lock.json"])["metadata_hashes"]
    for name in ("chat_template.jinja", "tokenizer.json"):
        require(sha(assets[name]) == hashes[name], "tokenizer asset changed")
    tokenizer = Tokenizer.from_buffer(assets["tokenizer.json"])
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"]).from_string(assets["chat_template.jinja"].decode())

    def count(messages):
        rendered = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
        return len(tokenizer.encode(rendered, add_special_tokens=False).ids)
    return count


def final_inputs(state, count):
    payload = state.payload
    target = payload["outcome"]["target"]
    entries, measurements = {}, []
    for role in evidence.ROLES:
        for error in (None, *REPAIRS):
            body = runtime.review_repair_packet(payload, error, target) if error else payload
            messages = runtime.messages(role, body)
            size = count(messages)
            require(type(size) is int and 0 < size <= 6144, "final or example correction exceeds input cap")
            measurements.append(dict(role=role, correction=error, messages_hash=digest(messages),
                                     input_tokens=size, headroom=6144-size))
            if not error:
                entries["final/" + role + ".json"] = encode(messages)
    return entries, measurements


def build(raw, records):
    state, assets = evidence.reconstruct(raw, records)
    count = token_counter(assets)
    plan = state.implementation
    for n in (5, 6):
        messages = parse(records[f"requests/{n:02d}-0.json"])["messages"]
        require(count(messages) == plan["tokenizer_receipt"]["input_tokens"], "initial token mismatch")
    entries, counts = final_inputs(state, count)
    entries.update({"parent/review.private.zip": raw, "REVIEW.md": (dual.ROOT / DOC).read_bytes()})
    entries.update({"job/" + name: data for name, data in records.items()})
    sources = {**subset(archive(raw), "source/"), **{n: (dual.ROOT / n).read_bytes() for n in SOURCES}}
    entries.update({"source/" + n: data for n, data in sources.items()})
    proposal = seal(dict(
        schema="seek-hacs-final-reviews-v1", status="pending_independent_review", allocation=16,
        parent_job=evidence.JOB, parent_result_hash=state.result["hash"], parent_implementation=plan["hash"],
        parent_plan_hash=state.parent["hash"], parent_packet_sha256=sha(raw),
        limits=limits(state.result, plan), cleanup_reserve_seconds=plan["cleanup_reserve_seconds"],
        placement=plan["placement"], worker_config_sha256=plan["worker_config_sha256"],
        final_payload_hash=digest(state.payload), measured_inputs=counts, actual_preflight_required=True,
        performed=list(state.search.used), role_order=list(evidence.ROLES),
        inputs={name: sha(data) for name, data in entries.items()},
        development_reuse=True, scientific_confirmation=False, method_matrix_unlocked=False,
        resource_approved=False, implementation_approved=False, model_calls=0, registry_mutations=0,
        job_submission_authorized=False, execution_authorized=False, installation_authorized=False,
        training_authorized=False, registry_mutation_authorized=False))
    entries["proposal.private.json"] = encode(proposal)
    return proposal, entries, state


def config(state, proposal):
    cfg = dual.base.settings(state.parent, state.implementation)
    cfg.update(hash=proposal["hash"], defender_budget=proposal["limits"]["new_logical"], victim_budget=0)
    return cfg


def live_check(state, proposal, records):
    require(not os.path.lexists(OUTPUT), "final review directory already claimed")
    require(evidence.snapshot() == records, "spent job evidence changed")
    registry = dual.base.Registry(dual.ROOT / "results/seek/semantic_v1/study")
    require(common.load(registry, 16) == state.parent, "allocation no longer matches")
    agents = config(state, proposal)["agents"]
    checks = {}
    for item in proposal["measured_inputs"]:
        if item["correction"] is None:
            role = item["role"]
            messages = runtime.messages(role, state.payload)
            measured = runtime.role_tokens.measure(agents, messages)
            require(measured == dict(state.implementation["tokenizer_receipt"], input_tokens=item["input_tokens"]),
                    "pinned tokenizer disagrees on " + role)
            checks[role] = measured
    return checks


def verify(raw, *, live=False):
    bundle = archive(raw)
    records = subset(bundle, "job/")
    proposal, entries, state = build(bundle["parent/review.private.zip"], records)
    report = checked(parse(bundle["cpu-checks.json"]))
    expected = {item["role"]: dict(state.implementation["tokenizer_receipt"], input_tokens=item["input_tokens"])
                for item in proposal["measured_inputs"] if item["correction"] is None}
    require(report["plan_hash"] == proposal["hash"] and report["model_calls"] == 0
            and report["execution_authorized"] is False and report["live_counts"] == expected
            and report["log_sha256"] == sha(bundle["cpu-tests.log"])
            and bundle == {**entries, "cpu-checks.json": encode(report), "cpu-tests.log": bundle["cpu-tests.log"]},
            "different proposal, packet bytes or CPU checks")
    if live:
        require(live_check(state, proposal, records) == expected, "live replay mismatch")
    return proposal, state


def package(output):
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir(), "use a fresh packet path")
    for root in (prior.OUTPUT, OUTPUT, dual.ROOT):
        require(not output.resolve().is_relative_to(root.resolve()), "private packet must be outside run and repo")
    records, raw = evidence.snapshot(), R2.read_bytes()
    proposal, entries, state = build(raw, records)
    cmd = ["-B", "-m", "unittest", "discover", "-v", "-s", str(Path(TEST).parent), "-p", Path(TEST).name]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    tests = subprocess.run([sys.executable, *cmd], cwd=dual.ROOT, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=180, check=True)
    require(b"Ran 0 tests" not in tests.stdout and tests.stdout.rstrip().endswith(b"OK"), "tests incomplete")
    counts = live_check(state, proposal, records)
    checks = seal(dict(plan_hash=proposal["hash"], controller_python=sys.version, command=["python", *cmd],
                       log_sha256=sha(tests.stdout), live_counts=counts, model_calls=0, execution_authorized=False))
    entries.update({"cpu-tests.log": tests.stdout, "cpu-checks.json": encode(checks)})
    output.mkdir(mode=0o700, exist_ok=False)
    path = output / "review.private.zip"
    report = prior.design.previous.write_zip(path, entries)
    rebuilt, _ = verify(path.read_bytes())
    require(proposal == rebuilt and records == evidence.snapshot(), "source or run changed during packaging")
    immutable_json(output / "proposal.private.json", proposal)
    return proposal, dict(**report, zip=str(path))


def authorize(proposal, packet_hash, review, authorization):
    """An old approval for the parent cannot authorize this additional job."""
    require(checked(proposal)["parent_result_hash"] == evidence.RESULT and authorization == proposal["hash"],
            "explicit final-review authorization required")
    require(review.get("schema") == REVIEW_SCHEMA and review.get("plan_hash") == proposal["hash"]
            and review.get("zip_sha256") == packet_hash and review.get("parent_result_hash") == evidence.RESULT
            and all(review.get(k) == "approve" for k in ("design_decision", "implementation_decision", "resource_decision"))
            and all(review.get(k) is True for k in ("independent", "accepted", "implementation_approved", "resource_approved"))
            and all(isinstance(review.get(k), str) and review[k].strip() for k in ("reviewer", "reason"))
            and review.get("execution_authorized") is False and review.get("job_submission_authorized") is False,
            "separate design, resource and implementation review required")
