"""One private two-GPU defender process for the job-1171116 final reviews only."""
import contextlib
import os
from pathlib import Path
import stat
import sys
import time

import hacs_final_contract as contract
import hacs_timeout_roles as roles
from hacs_final_evidence import ROLES, h, runtime, parse, require
from hacs_timeout_worker import Progress, ObservedGeneration, dual
from seek.schemas import Invalid, digest
from seek.storage import events


def active(context):
    require(context["controller_pid"] == os.getppid() and time.monotonic() < context["work_deadline"]
            and context["slurm_job"] == os.environ["SLURM_JOB_ID"]
            and context["gpu_allocation"] == roles.resources(os.environ)
            and not (contract.OUTPUT / "result.json").exists(), "inactive final controller")


def admit(request):
    out = contract.OUTPUT
    context = parse((out / "execution-context.json").read_bytes())
    active(context)
    raw = Path(context["packet"]).read_bytes()
    review = parse((out / "review.private.json").read_bytes())
    require(contract.sha(raw) == context["packet_sha256"] and digest(review) == context["decision_hash"],
            "changed review or archive")
    plan, state = contract.verify(raw)
    contract.authorize(plan, context["packet_sha256"], review, context["implementation"])
    require(request["request_id"] == "startup" and request["implementation"] == plan["hash"]
            and digest(request["config"]) == plan["worker_config_sha256"]
            and parse((out / "proposal.private.json").read_bytes()) == plan, "worker plan mismatch")
    # Only one process can load, including after an incomplete startup.
    with (out / "worker.claim").open("x") as handle:
        handle.write(str(os.getpid()))
    active(context)
    return context, state.payload


def dispatch(context, request, attempt, number, payload):
    """Independently match the next request to a durable charge and the frozen messages."""
    active(context)
    require(6 <= attempt <= 11 and 7 <= number <= 9, "no remaining final review")
    role, retry = ROLES[number-7], int("correction" in payload)
    key = dict(protocol=h.VERSION, plan=context["implementation"], logical=number, role=role,
               retry=retry, packet=payload)
    messages = runtime.messages(role, payload)
    out = contract.OUTPUT
    journal = events(out / "defender/events.jsonl")
    for i, row in enumerate(journal):
        require(row["sequence"] == i and row["id"] == digest([i, row["kind"], row["data"]]),
                "invalid final charge journal")
    reviews = [row["data"] for row in journal if row["kind"] == "logical_defender_call"]
    require(reviews == [dict(number=i, role=ROLES[i-7], phase="final_review") for i in range(7, number+1)]
            and sum(row["kind"] == "call_attempt" for row in journal) == attempt-5
            and journal[-1]["kind"] == "call_attempt"
            and journal[-1]["data"] == dict(key=digest(key), category="defender", phase="hacs_review",
                                            input_hash=digest(key), role=role, retry=retry),
            "uncharged or out-of-order attempt")
    name = f"{number:02d}-{retry}.json"
    require(request == dict(request_id=digest(key), attempt=attempt, messages=messages)
            and parse((out / "requests" / name).read_bytes()) == dict(key=key, messages=messages),
            "changed final messages")


def next_review(original, payload, number, result):
    """A later request is possible only after a validated reply or an ordinary correction."""
    if result["refusal"] or result["finish_reason"] != "stop":
        return None
    try:
        value = parse(result["text"])
    except (ValueError, RecursionError):
        return None
    if type(value) is not dict or roles.terminal_decision(value, "final_review"):
        return None
    target = original["outcome"]["target"]
    try:
        runtime.validate_review(value, ROLES[number-7], payload, target)
    except (Invalid, ValueError, TypeError, KeyError) as exc:
        if "correction" in payload:
            return None
        return number, runtime.review_repair_packet(original, str(exc), target)
    return (number+1, original) if number < 9 else None


def serve(fd):
    if fd < 3 or os.get_blocking(fd) or not stat.S_ISFIFO(os.fstat(fd).st_mode):
        raise ValueError("private nonblocking progress pipe required")
    progress = Progress(fd)
    startup = parse(sys.stdin.buffer.readline())
    with contextlib.redirect_stdout(sys.stderr):
        context, original = admit(startup)
        generator = dual.DualGenerator(startup["config"])
        generator.model = ObservedGeneration(generator.model, progress)
    dual.original.emit(dict(request_id="startup", result=generator.info))
    pending = (7, original)
    for attempt, line in enumerate(sys.stdin.buffer, 6):
        require(pending is not None, "final reviews closed")
        number, packet = pending
        request = parse(line)
        with contextlib.redirect_stdout(sys.stderr):
            dispatch(context, request, attempt, number, packet)
            progress.begin(attempt)
            result = generator.generate(request["messages"])
            pending = next_review(original, packet, number, result)
        dual.original.emit(dict(request_id=request["request_id"], result=result))
        progress.emit("reply_emitted")


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    serve(int(sys.argv[1]))
