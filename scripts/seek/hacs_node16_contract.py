"""Replay allocation 16 through job 1199623 and seal one proposed final-only continuation."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import hacs_final_contract as parent
import hacs_timeout_roles as roles
from hacs_final_contract import archive, checked, digest, encode, parse, require, seal, sha, subset
from hacs_final_evidence import ROLES, h, ledger, runtime
from seek.storage import immutable_json

ROOT, PRIVATE = parent.dual.ROOT, parent.dual.PRIVATE
PACKET = PRIVATE / "hacs-final-review-chlfem/packet/review.private.zip"
PARENT_ZIP = "ec3f92ea5f545eb843bcdd2102e9d383ab93f89760fd9b4d2d9bbd5af092d99f"
PARENT_PLAN = "7a5870908b7c99c6e65f4b00b38ba5e29acd58630de33923dcf5356c099c557f"
PARENT_REVIEW = "ad3ee05113498683253ecc99af877f6eddb189d48782b1108b6223d7f664a7d0"
RESULT = "88fb266b37b27bc94be63e933bc7bede62bc875aa890b23e140f5a4561eee1d1"
OUTPUT = PRIVATE / ("hacs-node16-final-" + RESULT)
GPU = "NVIDIA RTX 6000 Ada Generation"
REVIEW_SCHEMA = "independent_hacs_node16_final_v1"
DOC = "docs/seek/HACS_NODE16_FINAL.md"
TEST = parent.prior.WEB + "/tests/seek/test_hacs_node16_final.py"
SOURCES = (DOC, TEST, "scripts/seek/hacs_node16_contract.py", "scripts/seek/run_hacs_node16_final.py",
           "scripts/seek/hacs_node16_worker.py", "scripts/seek/hacs_node16.sbatch")
FILES = {"execution-context.json", "proposal.private.json", "review.private.json", "worker.claim",
         "result.json", "progress/01.json", "worker-starts/01.json", "requests/07-0.json",
         "preflight/07-0.json", "defender/events.jsonl"}


def snapshot():
    root = parent.OUTPUT
    require(root.is_dir() and not root.is_symlink(), "missing job 1199623")
    records = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        require(not path.is_symlink(), "link in failed job")
        if not path.is_dir():
            require(name in FILES and path.is_file(), "unexpected failed-job file " + name)
            records[name] = path.read_bytes()
    require(records.keys() == FILES, "missing failed-job evidence " + str(sorted(FILES - records.keys())))
    return records


def replay_timeout(old, state, records):
    """Never infer a model reply, abstention or exact generated-token count from progress."""
    require(records.keys() == FILES, "unexpected failed-job inventory")
    ctx = parse(records["execution-context.json"])
    review = parse(records["review.private.json"])
    result = checked(parse(records["result.json"]))
    require(ctx["slurm_job"] == "1199623" and ctx["implementation"] == old["hash"] == PARENT_PLAN
            and ctx["packet_sha256"] == PARENT_ZIP and ctx["decision_hash"] == digest(review) == PARENT_REVIEW
            and parse(records["proposal.private.json"]) == old and int(records["worker.claim"]) > 0,
            "wrong job, worker, plan or decision")
    parent.authorize(old, PARENT_ZIP, review, PARENT_PLAN)
    require(result["hash"] == RESULT and result["proposal_hash"] == old["hash"]
            and result["parent_result_hash"] == state.result["hash"] == old["parent_result_hash"]
            and result["status"] == "backend_failure" and result["simulated"] is False
            and result["failure"] == dict(type="TimeoutError", reason="complete reply deadline")
            and result["terminal_review"] is result["candidate"] is None
            and result["final_reviews_accepted"] == result["new_victim_responses"] == result["new_anchors"] == 0
            and result["prior_anchors_stable"] is True and result["scientific_confirmation"] is False
            and result["new_logical_defender_calls"] == result["new_physical_defender_attempts"] == 1,
            "wrong timeout result or new scientific evidence")
    sequence = ledger(records["defender/events.jsonl"], ["logical_defender_call", "call_attempt", "call_failed"])
    logical, attempt, failure = sequence
    # Event IDs do not cover the wall clock. Check the reported interval separately.
    require(0 < logical["time"] <= attempt["time"] < failure["time"]
            and failure["time"] - attempt["time"] >= roles.REPLY_SECONDS,
            "journal times inconsistent with the reply deadline")
    key = dict(protocol=h.VERSION, plan=PARENT_PLAN, logical=7, role="Action", retry=0, packet=state.payload)
    binding = dict(key=digest(key), category="defender", phase="hacs_review")
    messages = runtime.messages("Action", state.payload)
    require(logical["data"] == dict(number=7, role="Action", phase="final_review")
            and attempt["data"] == dict(**binding, input_hash=digest(key), role="Action", retry=0)
            and failure["data"] == dict(**binding, attempt=attempt["id"], error_type="TimeoutError")
            and parse(records["requests/07-0.json"]) == dict(key=key, messages=messages)
            and parse(records["preflight/07-0.json"]) == dict(state.implementation["tokenizer_receipt"],
                                                            input_tokens=5161), "unbound Action attempt")
    startup = parse(records["worker-starts/01.json"])
    roles.check_startup(startup["runtime"])
    progress = parse(records["progress/01.json"])
    samples = progress["events"]
    require(progress["best_effort"] is True and 0 < startup["seconds"] < roles.STARTUP_SECONDS
            and [(s["attempt"], s["event"], s["tokens"]) for s in samples] ==
            [(6, "request_received", 0), (6, "generation_start", 0), (6, "first_token", 1),
             (6, "every_32_tokens", 32), (6, "every_32_tokens", 64), (6, "every_32_tokens", 96)]
            and all(0 <= a["seconds"] < b["seconds"] < roles.REPLY_SECONDS
                    for a, b in zip(samples, samples[1:])), "unexpected worker progress")
    timing = dict(startup_seconds=startup["seconds"], attempt_seconds=failure["time"] - attempt["time"],
                  first_token_seconds=samples[2]["seconds"], last_sample_tokens=samples[-1]["tokens"],
                  last_sample_seconds=samples[-1]["seconds"], generated_tokens=None, timeout_cause_unverified=True)
    return result, timing


def limits(previous, result):
    logical = previous["prior_logical"] + result["new_logical_defender_calls"]
    physical = previous["prior_physical"] + result["new_physical_defender_attempts"]
    remaining = previous["cumulative_physical_limit"] - physical
    require(logical == result["cumulative_logical_defender_calls"] == 7
            and physical == result["cumulative_physical_defender_attempts"] == 6
            and previous["cumulative_logical_limit"] == 9 and remaining == 5
            and previous["prior_discovery"] == result["prior_discovery"] == 8
            and previous["prior_anchors"] == result["prior_anchors"] == 2, "prior charges changed")
    return dict(previous, node="node16", gpu_name=GPU, prior_logical=logical, prior_physical=physical,
                reviews=[dict(logical=i, role=role) for i, role in enumerate(ROLES, logical+1)],
                new_logical=len(ROLES), cumulative_logical_limit=logical+len(ROLES),
                new_physical_max=remaining, maximum_new_repairs=remaining-len(ROLES))


def build(raw, records):
    require(sha(raw) == PARENT_ZIP, "wrong final-review ZIP")
    old, state = parent.verify(raw)
    result, timing = replay_timeout(old, state, records)
    bundle = archive(raw)
    prior_runtime = parse(bundle["job/worker-starts/01.json"])["runtime"]
    require([d["name"] for d in prior_runtime["devices"]] == [GPU, GPU], "unknown reference hardware")
    entries = {"parent/review.private.zip": raw, "REVIEW.md": (ROOT / DOC).read_bytes()}
    entries.update({"job/" + name: data for name, data in records.items()})
    entries.update({name: data for name, data in bundle.items() if name.startswith(("source/", "final/"))})
    entries.update({"source/" + name: (ROOT / name).read_bytes() for name in SOURCES})
    plan = seal(dict(
        schema="seek-hacs-node16-final-v1", status="pending_independent_review", allocation=16,
        parent_job="1199623", parent_result_hash=result["hash"], parent_plan_hash=old["hash"],
        parent_packet_sha256=sha(raw), parent_review_hash=PARENT_REVIEW, timeout=timing,
        proposed_logical_increase=1, limits=limits(old["limits"], result),
        cleanup_reserve_seconds=old["cleanup_reserve_seconds"], placement=old["placement"],
        device_map_hash=digest(prior_runtime["device_map"]), worker_config_sha256=old["worker_config_sha256"],
        final_payload_hash=old["final_payload_hash"], measured_inputs=old["measured_inputs"],
        performed=old["performed"], role_order=old["role_order"], actual_preflight_required=True,
        inputs={name: sha(data) for name, data in entries.items()}, development_reuse=True,
        resource_approved=False, implementation_approved=False, job_submission_authorized=False,
        execution_authorized=False, installation_authorized=False, training_authorized=False,
        scientific_confirmation=False, method_matrix_unlocked=False, registry_mutation_authorized=False,
        model_calls=0, registry_mutations=0))
    entries["proposal.private.json"] = encode(plan)
    return plan, entries, state


def expected_counts(state, plan):
    return {m["role"]: dict(state.implementation["tokenizer_receipt"], input_tokens=m["input_tokens"])
            for m in plan["measured_inputs"] if m["correction"] is None}


def live_check(state, plan, entries):
    require(not os.path.lexists(OUTPUT), "node16 continuation already claimed")
    require(snapshot() == subset(entries, "job/") and PACKET.read_bytes() == entries["parent/review.private.zip"]
            and parent.evidence.snapshot() == subset(archive(entries["parent/review.private.zip"]), "job/"),
            "historical records changed")
    study = parent.dual.base.Registry(ROOT / "results/seek/semantic_v1/study")
    require(parent.common.load(study, 16) == state.parent, "allocation 16 changed")
    config = parent.config(state, plan)["agents"]
    counts = {role: runtime.role_tokens.measure(config, parse(entries[f"final/{role}.json"])) for role in ROLES}
    require(counts == expected_counts(state, plan), "live tokenizer drift")
    return counts


def verify(raw, *, live=False):
    bundle = archive(raw)
    plan, entries, state = build(bundle["parent/review.private.zip"], subset(bundle, "job/"))
    receipt = checked(parse(bundle["cpu-checks.json"]))
    log = bundle["cpu-tests.log"]
    require(receipt["plan_hash"] == plan["hash"] and receipt["live_counts"] == expected_counts(state, plan)
            and receipt["model_calls"] == 0 and receipt["execution_authorized"] is False
            and receipt["log_sha256"] == sha(log) and log.rstrip().endswith(b"OK") and b"Ran 0 tests" not in log
            and bundle == {**entries, "cpu-checks.json": encode(receipt), "cpu-tests.log": log},
            "packet, checks or source mismatch")
    if live:
        live_check(state, plan, entries)
    return plan, state


def package():
    plan, entries, state = build(PACKET.read_bytes(), snapshot())
    counts = live_check(state, plan, entries)
    cmd = ["-B", "-m", "unittest", "discover", "-v", "-s", str(Path(TEST).parent), "-p", Path(TEST).name]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    output = Path(tempfile.mkdtemp(prefix="hacs-node16-review-", dir=PRIVATE))
    print("Private evidence", output, flush=True)
    log = output / "cpu-tests.log"
    with log.open("xb") as stream:
        subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, timeout=180, check=True)
    entries["cpu-tests.log"] = log.read_bytes()
    entries["cpu-checks.json"] = encode(seal(dict(plan_hash=plan["hash"], controller_python=sys.version,
        command=["python", *cmd], log_sha256=sha(entries["cpu-tests.log"]), live_counts=counts,
        model_calls=0, execution_authorized=False)))
    path = output / "review.private.zip"
    info = parent.prior.design.previous.write_zip(path, entries)
    require(verify(path.read_bytes(), live=True)[0] == plan, "round-trip verification failed")
    immutable_json(output / "proposal.private.json", plan)
    return plan, dict(**info, zip=str(path))


def check_review(plan, packet_hash, review):
    require(checked(plan)["parent_result_hash"] == RESULT
            and review.get("schema") == REVIEW_SCHEMA and review.get("plan_hash") == plan["hash"]
            and review.get("zip_sha256") == packet_hash and review.get("parent_result_hash") == RESULT
            and review.get("cumulative_logical_limit") == 10 and review.get("cumulative_physical_limit") == 11
            and all(review.get(k) == "approve" for k in ("design_decision", "implementation_decision", "resource_decision"))
            and all(review.get(k) is True for k in ("independent", "accepted", "implementation_approved", "resource_approved"))
            and all(isinstance(review.get(k), str) and review[k].strip() for k in ("reviewer", "reason"))
            and review.get("execution_authorized") is False and review.get("job_submission_authorized") is False,
            "new independent design, resource and implementation review required")


def authorize(plan, packet_hash, review, authorization):
    check_review(plan, packet_hash, review)
    require(plan["hash"] == authorization, "explicit authorization for this node16 plan required")
