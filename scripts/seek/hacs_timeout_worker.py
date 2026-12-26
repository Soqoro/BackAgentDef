"""Private subprocess for one reviewed allocation. Inherit the dual GPU generator."""
import contextlib
import json
import os
from pathlib import Path
import stat
import sys
import time

import hacs_dual_gpu_worker as dual
from hacs_timeout_io import strict_json
from seek.schemas import digest
from seek.storage import events, read_json


class Progress:
    """Small atomic records. Never wait for the reader, even if it disappears."""
    def __init__(self, fd):
        self.fd = fd

    def begin(self, number):
        self.start = time.monotonic()
        self.number = number
        self.prompt = True
        self.count = 0
        self.emit("request_received")

    def emit(self, event):
        record = [self.number, event, self.count, round(time.monotonic() - self.start, 6)]
        try:
            os.write(self.fd, json.dumps(record).encode() + b"\n")
        except OSError:
            pass  # Dropped diagnostics have no effect on the reply protocol.

    def put(self, value):
        # Greedy, batch size one. Transformers sends the whole prompt first.
        if self.prompt:
            self.prompt = False
            return
        self.count += 1
        if self.count == 1:
            self.emit("first_token")
        elif self.count % 32 == 0:
            self.emit("every_32_tokens")

    def end(self):
        pass


class ObservedGeneration:
    """A transparent adapter for the single generate() used by Generator.generate."""
    def __init__(self, model, progress):
        self.model, self.progress = model, progress

    def generate(self, **kwargs):
        self.progress.emit("generation_start")
        ids = self.model.generate(**kwargs, streamer=self.progress)
        self.progress.emit("generation_end")
        return ids


def admit(request):
    """Only serve the live, authorized controller at its claimed location."""
    import hacs_timeout_contract as contract
    allocation = contract.roles.resources(os.environ)
    out = contract.OUTPUT
    context = strict_json((out / "execution-context.json").read_bytes())
    if (context["gpu_allocation"] != allocation or context["controller_pid"] != os.getppid()
            or context["slurm_job"] != os.environ["SLURM_JOB_ID"]
            or context["implementation"] != request["implementation"] or (out / "result.json").exists()):
        raise ValueError("unbound controller")
    plan = strict_json((out / "implementation.private.json").read_bytes())
    review = strict_json((out / "implementation-review.private.json").read_bytes())
    contract.authorize(plan, contract.sha(Path(context["packet"]).read_bytes()), review, context["implementation"])
    if (time.monotonic() >= context["work_deadline"] or digest(request["config"]) != plan["worker_config_sha256"]
            or contract.sha(Path(__file__).read_bytes()) != plan["source_files"]["scripts/seek/hacs_timeout_worker.py"]
            or contract.sha(Path(dual.__file__).read_bytes()) != plan["source_files"]["scripts/seek/hacs_dual_gpu_worker.py"]):
        raise ValueError("worker configuration or source changed")
    return out, context


def check_dispatch(out, context, request):
    rows = events(out / "defender/events.jsonl")
    charges = [row for row in rows if row["kind"] == "call_attempt"]
    if (os.getppid() != context["controller_pid"] or time.monotonic() >= context["work_deadline"]
            or not charges or charges[-1] != rows[-1] or request["attempt"] != 3 + len(charges)
            or request["attempt"] > 12 or charges[-1]["data"]["key"] != request["request_id"]):
        raise ValueError("unbound defender request")
    logical = [row["data"]["number"] for row in rows if row["kind"] == "logical_defender_call"]
    retry = charges[-1]["data"]["retry"]
    if not 1 <= len(logical) <= 5 or logical != list(range(5, 5 + len(logical))) or retry not in (0, 1):
        raise ValueError("unbound logical review")
    saved = read_json(out / "requests" / f"{logical[-1]:02d}-{retry}.json")
    if (digest(saved["key"]) != request["request_id"] or saved["key"]["plan"] != context["implementation"]
            or saved["messages"] != request["messages"]):
        raise ValueError("worker packet differs from charge")


def serve(fd):
    if (not os.environ.get("SLURM_JOB_ID") or fd < 3 or os.get_blocking(fd)
            or not stat.S_ISFIFO(os.fstat(fd).st_mode)):
        raise ValueError("private nonblocking progress pipe required")
    progress = Progress(fd)
    generator = None
    last = 3
    for line in sys.stdin.buffer:
        request = strict_json(line)
        key = request["request_id"]
        with contextlib.redirect_stdout(sys.stderr):
            if generator is None:
                if key != "startup":
                    raise ValueError("missing startup")
                out, context = admit(request)
                generator = dual.DualGenerator(request["config"])
                generator.model = ObservedGeneration(generator.model, progress)
                result = generator.info
            else:
                progress.begin(request["attempt"])
                if request["attempt"] <= last:
                    raise ValueError("duplicate attempt")
                check_dispatch(out, context, request)
                last = request["attempt"]
                result = generator.generate(request["messages"])
        dual.original.emit(dict(request_id=key, result=result))
        if key != "startup":
            progress.emit("reply_emitted")


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    serve(int(sys.argv[1]))
