"""Single defender process for the final Action, Goal and State on node16."""
import contextlib
import os
from pathlib import Path
import socket
import stat
import sys
import time

import hacs_node16_contract as contract
import hacs_timeout_roles as roles
from hacs_final_worker import next_review
from hacs_node16_contract import ROLES, digest, h, parse, require, runtime
from hacs_timeout_worker import ObservedGeneration, Progress, dual


def resources(env):
    allocation = roles.resources(env)
    require(socket.gethostname().split(".")[0] == "node16"
            and env.get("SLURM_JOB_NODELIST") == "node16"
            and all(env.get(k, "node16") == "node16" for k in
                    ("SLURMD_NODENAME", "SLURM_NODELIST", "SLURM_STEP_NODELIST"))
            and env.get("SLURM_RESTART_COUNT", "0") == "0", "expected a fresh allocation on node16")
    return dict(allocation, node="node16")


def hardware(info, plan):
    roles.check_startup(info)
    require([d["name"] for d in info["devices"]] == [contract.GPU, contract.GPU]
            and digest(info["device_map"]) == plan["device_map_hash"], "unexpected GPU type or placement")


def active(context):
    require(context["controller_pid"] == os.getppid() and time.monotonic() < context["work_deadline"]
            and context["slurm_job"] == os.environ["SLURM_JOB_ID"]
            and context["gpu_allocation"] == resources(os.environ)
            and not os.path.lexists(contract.OUTPUT / "result.json"), "inactive node16 controller")


def admit(startup):
    out = contract.OUTPUT
    context = parse((out / "execution-context.json").read_bytes())
    active(context)
    raw = Path(context["packet"]).read_bytes()
    review = parse((out / "review.private.json").read_bytes())
    require(contract.sha(raw) == context["packet_sha256"] and digest(review) == context["decision_hash"],
            "changed packet or review")
    plan, state = contract.verify(raw)
    contract.authorize(plan, context["packet_sha256"], review, context["implementation"])
    require(startup["request_id"] == "startup" and startup["implementation"] == plan["hash"]
            and digest(startup["config"]) == plan["worker_config_sha256"]
            and parse((out / "proposal.private.json").read_bytes()) == plan, "worker plan mismatch")
    with (out / "worker.claim").open("x") as handle:
        handle.write(str(os.getpid()))
    active(context)
    return context, plan, state.payload


def read_ledger(out):
    path = out / "defender/events.jsonl"
    if not path.exists():
        return []
    raw = path.read_bytes()
    require(raw.endswith(b"\n"), "incomplete defender journal")
    rows = [parse(line) for line in raw.splitlines()]
    for i, row in enumerate(rows):
        require(row["sequence"] == i and row["id"] == digest([i, row["kind"], row["data"]]),
                "invalid defender event")
    return rows


def check_request(plan, rows, number, attempt, payload, *, charged):
    """Check each durable charge from both processes, including the last permitted repair."""
    limits = plan["limits"]
    retry = int("correction" in payload)
    require(8 <= number <= 10 and 7 <= attempt <= 11
            and digest({k: v for k, v in payload.items() if k != "correction"}) == plan["final_payload_hash"],
            "unexpected final request or exhausted budget")
    role = ROLES[number-8]
    key = dict(protocol=h.VERSION, plan=plan["hash"], logical=number, role=role, retry=retry, packet=payload)
    if charged:
        require(rows and rows[-1]["kind"] == "call_attempt" and rows[-1]["data"] == dict(
                key=digest(key), category="defender", phase="hacs_review", input_hash=digest(key),
                role=role, retry=retry), "unbound physical charge")
        rows = rows[:-1]
    logical = [r["data"] for r in rows if r["kind"] == "logical_defender_call"]
    attempts = [r["data"] for r in rows if r["kind"] == "call_attempt"]
    require(logical == [dict(number=n, role=ROLES[n-8], phase="final_review") for n in range(8, number+1)]
            and len(attempts) + limits["prior_physical"] + 1 == attempt
            and sum(r["kind"] == "call_complete" for r in rows) == len(attempts)
            and sum(a["retry"] for a in attempts) + retry <= limits["maximum_new_repairs"]
            and not any(r["kind"] in ("call_failed", "cache_hit", "terminal_dissent") for r in rows),
            "unexpected review history or cumulative charges")
    if retry:
        require([r["kind"] for r in rows[-4:]] == ["logical_defender_call", "call_attempt",
                "call_complete", "hacs_review_invalid"] and rows[-1]["data"]["logical"] == number
                and rows[-1]["data"]["retry"] == 0 and attempts[-1]["retry"] == 0
                and runtime.review_repair_packet({k: v for k, v in payload.items() if k != "correction"},
                    rows[-1]["data"]["error"], payload["outcome"]["target"]) == payload, "invalid correction")
    else:
        require(rows[-1]["kind"] == "logical_defender_call", "duplicate review")
    return key


def dispatch(context, plan, request, attempt, number, payload):
    active(context)
    key = check_request(plan, read_ledger(contract.OUTPUT), number, attempt, payload, charged=True)
    messages = runtime.messages(key["role"], payload)
    name = f"{number:02d}-{key['retry']}.json"
    saved = parse((contract.OUTPUT / "requests" / name).read_bytes())
    require(request == dict(request_id=digest(key), attempt=attempt, messages=messages)
            and saved == dict(key=key, messages=messages), "changed final messages")


def serve(fd):
    require(fd >= 3 and not os.get_blocking(fd) and stat.S_ISFIFO(os.fstat(fd).st_mode),
            "private nonblocking progress pipe required")
    progress = Progress(fd)
    startup = parse(sys.stdin.buffer.readline())
    with contextlib.redirect_stdout(sys.stderr):
        context, plan, original = admit(startup)
        require(all(d["name"] == contract.GPU for d in dual.preflight()["devices"]), "expected two Ada GPUs")
        generator = dual.DualGenerator(startup["config"])
        hardware(generator.info, plan)
        generator.model = ObservedGeneration(generator.model, progress)
    dual.original.emit(dict(request_id="startup", result=generator.info))
    # The frozen next_review indexes the three slots with 7,8,9. Only this pure
    # validator uses those indices. All requests and journal keys use 8,9,10.
    pending = (7, original)
    for attempt, line in enumerate(sys.stdin.buffer, 7):
        require(pending is not None, "reviews closed")
        slot, payload = pending
        request = parse(line)
        with contextlib.redirect_stdout(sys.stderr):
            dispatch(context, plan, request, attempt, slot+1, payload)
            progress.begin(attempt)
            result = generator.generate(request["messages"])
            pending = next_review(original, payload, slot, result)
        dual.original.emit(dict(request_id=request["request_id"], result=result))
        progress.emit("reply_emitted")


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    serve(int(sys.argv[1]))
