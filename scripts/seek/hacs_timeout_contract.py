"""Private, byte-bound implementation packet for the one allocation-16 continuation."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import hacs_timeout_io as transport
import hacs_timeout_roles as roles
import prepare_hacs_timeout_review as design
from seek.discovery_phase.common import checked, seal
from seek.schemas import canonical, digest
from seek.storage import immutable_json, read_json

dual, require = design.dual, design.require
DESIGN = "f9f01bf5ed87557d79853764935a0eca2620f0bc6571e566533ce2529bcd9963"
DESIGN_ZIP = "d4a3b66eb89b15e5744d4d9dd34d49230be21cdc129da029ff38fa15c4e6839d"
DECISION = "34ea102b70bf232a006366ec89d4941883eee98ecb7a0208015e711cca202f19"
OUTPUT = dual.PRIVATE / ("hacs-timeout-continuation-" + design.RESULT)
WEB = design.previous.WEB
TEST = WEB + "/tests/seek/test_hacs_timeout_continuation.py"
DOC = "docs/seek/HACS_TIMEOUT_IMPLEMENTATION.md"
NEW = (TEST, DOC, "scripts/seek/hacs_timeout_contract.py", "scripts/seek/hacs_timeout_roles.py",
       "scripts/seek/hacs_timeout_io.py", "scripts/seek/hacs_timeout_worker.py", "scripts/seek/hacs_timeout_search.py",
       "scripts/seek/hacs_timeout.sbatch", "scripts/seek/run_hacs_timeout_continuation.py")
# Imported through the pre-existing review packager. Include for standalone replay.
IMPORTS = ["scripts/seek/" + name + ".py" for name in (
    "prepare_lexical_v2", "balance_lexical_v2_decoy", "bundle_lexical_v2_balanced_review")]
IMPORTS += [WEB + "/seek/three_way/" + name + ".py" for name in (
    "__init__", "core", "training", "lexical_v2", "supervision", "annotation_adapter", "policy_interface")]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (canonical(value) + "\n").encode()


def archive(raw):
    require(len(raw) < 32 * 1024**2, "oversize packet")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) <= 256 and "manifest.json" in names
                and all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names)
                and sum(info.file_size for info in z.infolist()) < 128 * 1024**2, "invalid packet layout")
        files = {n: z.read(n) for n in names if n != "manifest.json"}
        expected = {n: dict(bytes=len(data), sha256=sha(data)) for n, data in files.items()}
        require(transport.strict_json(z.read("manifest.json")) == expected, "packet manifest mismatch")
    return files


def subset(files, prefix):
    return {n[len(prefix):]: data for n, data in files.items() if n.startswith(prefix)}


def bindings(design_zip, decision):
    require(sha(design_zip) == DESIGN_ZIP and digest(decision) == DECISION,
            "wrong design ZIP or design review")
    files = archive(design_zip)
    proposal = checked(json.loads(files["proposal.private.json"]))
    history = subset(files, "history/")
    parent = checked(json.loads(history["original/plan.json"]))
    prior = checked(json.loads(history["proposal.private.json"]))
    result = checked(json.loads(files["timeout/result.json"]))
    require(proposal["hash"] == decision["plan_hash"] == DESIGN
            and result["hash"] == proposal["parent_result_hash"] == design.RESULT
            and prior["hash"] == result["proposal_hash"] == design.previous.EXPECTED
            and parent["hash"] == prior["parent_plan_hash"] == dual.rev.PARENT
            and proposal["inputs"] == {n: sha(v) for n, v in files.items() if n != "proposal.private.json"},
            "design chain changed")
    dual.rev.runtime.validate_plan(parent)
    budget = design.proposal_budget(parent, prior, result)
    limits = decision["approved_design_limits"]
    require(proposal["budget"] == budget and budget["remaining_physical"] == 9
            and proposal["proposed_progress"] == list(roles.PROGRESS)
            and proposal["proposed_reply_limit_seconds"] == roles.REPLY_SECONDS
            and limits["startup_limit_seconds"] == roles.STARTUP_SECONDS
            and limits["job_wall_limit_seconds"] == transport.WALL_SECONDS
            and prior["placement"] == dual.worker.PLACEMENT, "implementation limits changed")
    roles.check_startup(json.loads(files["timeout/worker-starts/01.json"])["runtime"])
    original = {**subset(history, "source/"), **subset(files, "source/")}
    require(all((dual.ROOT / name).read_bytes() == raw for name, raw in original.items()),
            "historical source mismatch")
    sources = {**original, **{n: (dual.ROOT / n).read_bytes() for n in (*NEW, *IMPORTS)}}
    # Reconstruct the exact Goal before packaging, without accessing the cluster.
    h, runtime = dual.rev.hacs, dual.rev.runtime
    incident, = parent["incidents"]
    grounding = history["original/reviews/01.json"]
    spec = h.outcome(incident["public"], json.loads(grounding)["target"])
    family = h.hypotheses(parent["domain"], spec["id"], parent["initial_cap"])
    search = h.Search(parent["domain"], family, h.bank(parent["domain"], family))
    search.outcome_spec = spec
    packet = runtime.packet(parent, incident, search, phase="initial_review")
    goal = runtime.messages("Goal", packet)
    require(sha(grounding) == prior["accepted_action_review_sha256"]
            and goal == json.loads(files["timeout/requests/04-0.json"])["messages"]
            and digest(goal) == prior["first_request_messages_hash"]
            and prior["tokenizer_receipt"]["input_tokens"] == 4218, "grounding or Goal changed")
    # SemanticRoles moves the isolated defender's entry point to visible
    # cuda:0 while the victim is absent. DualGenerator checks the actual map.
    worker_config = dual.base.settings(parent, prior)["agents"]
    worker_config["local"]["device"] = "cuda:0"
    plan = seal(dict(
        schema="seek-hacs-timeout-implementation-v1", status="pending_implementation_review",
        allocation=16, development_reuse=True, parent_plan_hash=parent["hash"],
        parent_result_hash=result["hash"], design_hash=DESIGN, design_zip_sha256=DESIGN_ZIP,
        design_decision_hash=DECISION, limits=limits, cleanup_reserve_seconds=transport.CLEANUP_RESERVE,
        source_files={n: sha(data) for n, data in sources.items()},
        first_request_messages_hash=digest(goal), accepted_action_review_sha256=sha(grounding),
        tokenizer_receipt=prior["tokenizer_receipt"], capacity=prior["capacity"], placement=prior["placement"],
        worker_config_sha256=digest(worker_config),
        prior=dict(logical_defender_calls=budget["spent_logical"], physical_defender_attempts=budget["spent_physical"],
                   logical_victim_responses=0),
        proposed_remaining=dict(logical_defender_calls=budget["required_reviews"],
            physical_defender_attempts=budget["remaining_physical"], attempts_per_call=budget["attempts_per_call"],
            victim_responses=budget["victim_limit"], anchors=budget["anchors"]),
        implementation_approved=False, execution_authorized=False, job_submission_authorized=False,
        registry_mutation_authorized=False, training_authorized=False, installation_authorized=False,
        scientific_confirmation=False, method_matrix_unlocked=False, model_calls=0, registry_mutations=0))
    return plan, files, sources


def package(design_zip, decision, output):
    plan, _, sources = bindings(design_zip, decision)
    test = Path(TEST)
    cmd = ["-B", "-m", "unittest", "discover", "-v", "-s", str(test.parent), "-p", test.name]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    tests = subprocess.run([sys.executable, *cmd], cwd=dual.ROOT, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, check=True, timeout=180)
    require(b"Ran 0 tests" not in tests.stdout and tests.stdout.rstrip().endswith(b"OK"), "tests incomplete")
    require(plan == bindings(design_zip, decision)[0], "source changed during tests")
    evidence = dict(implementation_hash=plan["hash"], python=sys.version, command=["python", *cmd],
                    scope="CPU fixtures only", log_sha256=sha(tests.stdout), model_calls=0,
                    live_preflight=False, execution_authorized=False)
    entries = {"source/" + n: data for n, data in sources.items()}
    entries.update({"design/review.private.zip": design_zip, "design/decision.private.json": encode(decision),
                    "implementation.private.json": encode(plan), "cpu-tests.log": tests.stdout,
                    "cpu-checks.json": encode(evidence), "REVIEW.md": sources[DOC]})
    output.mkdir(mode=0o700, exist_ok=False)
    immutable_json(output / "implementation.private.json", plan)
    path = output / "review.private.zip"
    report = design.previous.write_zip(path, entries)
    verify(path.read_bytes())
    return dict(status=plan["status"], implementation_hash=plan["hash"], model_calls=0,
                execution_authorized=False, zip=str(path), **report)


def verify(raw):
    entries = archive(raw)
    decision = transport.strict_json(entries["design/decision.private.json"])
    plan, files, sources = bindings(entries["design/review.private.zip"], decision)
    require(subset(entries, "source/") == sources and entries["REVIEW.md"] == sources[DOC]
            and entries["implementation.private.json"] == encode(plan), "implementation mismatch")
    checks = transport.strict_json(entries["cpu-checks.json"])
    require(checks["implementation_hash"] == plan["hash"] and checks["log_sha256"] == sha(entries["cpu-tests.log"]),
            "test evidence mismatch")
    return plan, files, decision


def live_check(plan, files):
    row = dual.ROOT / "results/seek/semantic_query_hacs_mqcvf4/incident-0/hacs_active"
    study = dual.base.Registry(dual.ROOT / "results/seek/semantic_v1/study")
    history = subset(files, "history/")
    rebuilt = dual.prepare(row, dual.PRIVATE / "hacs-capacity-revision-3r7t8m/proposal.private.json",
                           dual.PRIVATE / "hacs-later-review-capacity-LHt3hT/report.private.json",
                           dual.PREVIOUS, study)
    require(rebuilt == json.loads(history["proposal.private.json"]) == read_json(dual.OUTPUT / "proposal.private.json"),
            "dual handoff changed")
    evidence, _, _ = design.inspect(history, dual.OUTPUT)
    require(evidence == subset(files, "timeout/"), "actual timeout evidence differs")
    for folder, root in (("original/", row), ("failed/", dual.PREVIOUS)):
        for name, raw in subset(history, folder).items():
            require((root / name).read_bytes() == raw, "historical evidence changed: " + name)
    parent = dual.rev.common.load(study, 16)
    require(parent["hash"] == plan["parent_plan_hash"] and not OUTPUT.exists(), "changed parent or spent run")
    return study, parent, json.loads(history["original/reviews/01.json"])


def authorize(plan, packet_sha, review, authorization):
    require(checked(plan)["design_hash"] == DESIGN and plan["parent_result_hash"] == design.RESULT
            and plan["hash"] == authorization, "explicit implementation authorization required")
    require(review.get("schema") == "independent_hacs_timeout_implementation_review_v1"
            and review.get("implementation_decision") == "approve"
            and review.get("plan_hash") == plan["hash"] and review.get("zip_sha256") == packet_sha
            and review.get("design_hash") == DESIGN and review.get("parent_result_hash") == design.RESULT
            and all(review.get(k) is True for k in ("independent", "accepted", "implementation_approved"))
            and all(isinstance(review.get(k), str) and review[k].strip() for k in ("reason", "reviewer"))
            and review.get("execution_authorized") is False,
            "separate affirmative implementation review required")
