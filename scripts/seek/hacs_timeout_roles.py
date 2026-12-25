"""Allocation 16 only. Admission around the frozen HACS review_call protocol."""
import json
import math
import os
from pathlib import Path
import subprocess
import time

import hacs_timeout_io as transport
import run_hacs_dual_gpu_continuation as dual
from seek.schemas import digest
from seek.storage import events, immutable_json, read_json

require = dual.require
worker = dual.worker
PROGRESS = ("request_received", "generation_start", "first_token",
            "every_32_tokens", "generation_end", "reply_emitted")
STARTUP_SECONDS = 1800
REPLY_SECONDS = 600


def check_startup(info):
    placement = worker.PLACEMENT
    require(info["status"] == "ready" and info["placement"] == placement
            and info["model"] == worker.MODEL and info["lock_sha256"] == worker.LOCK
            and info["packages"] == worker.PACKAGES and info["weight_hashes_verified"] is True
            and info["generation"] == "greedy" and info["thinking"] is False
            and set(info["device_map"].values()) == {0, 1}
            and info["device"] in ("cuda:0", "cuda:1")
            and len(info["devices"]) == len(info["weight_bytes"]) == len(info["loaded_free_bytes"]) == 2,
            "unexpected timeout worker handshake")
    for i, card in enumerate(info["devices"]):
        require(card["device"] == f"cuda:{i}" and card["native_bf16"] is True
                and card["total_bytes"] >= placement["min_total_gib"] * worker.GIB
                and card["free_bytes"] >= placement["min_free_gib"] * worker.GIB
                and 0 < info["weight_bytes"][i] <= placement["max_weights_gib"] * worker.GIB
                and info["loaded_free_bytes"][i] >= placement["min_loaded_free_gib"] * worker.GIB,
                "worker hardware receipt outside limits")


def diagnostic_sample(fd):
    """Bound even a faulty producer. Retain only the fixed numerical event schema."""
    try:
        raw = os.read(fd, 65536)
    except OSError:
        return []
    rows = []
    for line in raw.splitlines()[:256]:
        try:
            number, event, count, elapsed = json.loads(line)
            if (type(number) is int and 4 <= number <= 12 and event in PROGRESS
                    and type(count) is int and 0 <= count <= 768
                    and type(elapsed) in (float, int) and 0 <= elapsed <= 10800 and math.isfinite(elapsed)):
                rows.append(dict(attempt=number, event=event, tokens=count, seconds=elapsed))
        except (ValueError, TypeError, RecursionError):
            continue
    return rows


class TimeoutRoles(dual.rev.runtime.Roles):
    """Keep the original messages, validators and journals. No lazy worker startup."""
    def __init__(self, config, out, plan, stop):
        super().__init__(config)
        self.out, self.plan, self.stop = out, plan, stop
        self.progress = None
        self.samples = []
        self.starts = 0
        self.logical, self.attempts, self.repairs = 4, 3, 0
        self.in_call = 0
        self.dead = False

    def _ledger(self):
        rows = events(self.out / "defender/events.jsonl")
        for i, row in enumerate(rows):
            require(row["sequence"] == i and row["id"] == digest([i, row["kind"], row["data"]]),
                    "invalid continuation journal")
        return rows

    def _start(self):
        if self.process is not None:
            require(self.process.poll() is None, "lost defender worker")
            return
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        local = self.config["local"]
        require(local["startup_seconds"] == STARTUP_SECONDS and self.config["timeout_seconds"] == 300,
                "original manifest changed")
        started = time.monotonic()
        deadline = min(self.stop, started + STARTUP_SECONDS)
        self.starts += 1
        self.samples = []
        self.progress, send = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            self.process = subprocess.Popen(
                [local["python"], "-B", "-u", str(Path(__file__).with_name("hacs_timeout_worker.py")), str(send)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, pass_fds=(send,), env=env)
        finally:
            os.close(send)
        request = dict(request_id="startup", config=self.config, implementation=self.plan["hash"])
        info = transport.exchange(self.process, request, deadline)
        check_startup(info)
        require(self.process.poll() is None, "defender exited during startup")
        transport.remaining(deadline)
        self.runtime = info
        immutable_json(self.out / "worker-starts" / f"{self.starts:02d}.json",
                       dict(seconds=time.monotonic() - started, runtime=info))

    def prepare_review(self):
        """The inherited controller journals the logical call just after this hook."""
        transport.remaining(self.stop)
        rows = self._ledger()
        require(not self.dead and self.logical < 9 and self.attempts < 12
                and [r["data"]["number"] for r in rows if r["kind"] == "logical_defender_call"]
                == list(range(5, self.logical + 1))
                and 3 + sum(r["kind"] == "call_attempt" for r in rows) == self.attempts
                and (not rows or rows[-1]["kind"] == "call_complete"),
                "logical admission refused")
        try:
            self._start()
            transport.remaining(self.stop)
        except Exception:
            self.dead = True
            self.close()
            raise
        self.logical += 1
        self.in_call = 0

    def _admit(self, role, payload, *, charged):
        transport.remaining(self.stop)
        retry = int("correction" in payload)
        require(not self.dead and 5 <= self.logical <= 9 and self.in_call == retry
                and self.attempts < 12 and self.repairs + retry <= 4,
                "defender attempt or repair limit reached")
        rows = self._ledger()
        key = dict(protocol=dual.rev.hacs.VERSION, plan=self.plan["hash"], logical=self.logical,
                   role=role, retry=retry, packet=payload)
        if charged:
            last = rows.pop()
            require(last["kind"] == "call_attempt" and last["data"] == dict(
                key=digest(key), category="defender", phase="hacs_review",
                input_hash=digest(key), role=role, retry=retry), "unbound physical attempt")
        attempts = [r["data"] for r in rows if r["kind"] == "call_attempt"]
        logical = [r["data"] for r in rows if r["kind"] == "logical_defender_call"]
        require([r["number"] for r in logical] == list(range(5, self.logical + 1))
                and logical[-1] == dict(number=self.logical, role=role, phase=payload["phase"])
                and len(attempts) + 3 == self.attempts and sum(r["retry"] for r in attempts) == self.repairs,
                "continuation charges disagree")
        if retry:
            invalid = rows[-1]
            require(invalid["kind"] == "hacs_review_invalid" and invalid["data"]["logical"] == self.logical
                    and invalid["data"]["retry"] == 0 and rows[-2]["kind"] == "call_complete"
                    and rows[-3]["kind"] == "call_attempt" and rows[-4]["kind"] == "logical_defender_call",
                    "repair requires a completed invalid first response")
        else:
            require(rows[-1]["kind"] == "logical_defender_call", "duplicate or uncharged request")
        return key

    def messages(self, role, payload):
        # Also called for the initial Goal digest. Check without spending before
        # review_call can persist a request, run tokenization or charge an attempt.
        self._admit(role, payload, charged=False)
        return dual.rev.runtime.messages(role, payload)

    def call(self, role, payload):
        # Journal.call has fsynced this physical charge. Never retry transport.
        started = time.monotonic()
        deadline = min(self.stop, started + REPLY_SECONDS)
        try:
            key = self._admit(role, payload, charged=True)
            self.in_call += 1
            self.attempts += 1
            self.repairs += key["retry"]
            name = f"{self.logical:02d}-{key['retry']}.json"
            receipt = read_json(self.out / "preflight" / name)
            messages = dual.rev.runtime.messages(role, payload)
            require(read_json(self.out / "requests" / name) == dict(key=key, messages=messages)
                    and receipt["model"] == worker.MODEL and receipt["lock_sha256"] == worker.LOCK
                    and receipt["model_loaded"] is False and 0 < receipt["input_tokens"] <= 6144,
                    "preflight or saved request mismatch")
            if self.attempts == 4:
                require(receipt == self.plan["tokenizer_receipt"] and role == "Goal"
                        and digest(messages) == self.plan["first_request_messages_hash"], "Goal changed")
            request = dict(request_id=digest(key), attempt=self.attempts, messages=messages)
            result = self._dispatch(request, deadline)
            require(result["usage"]["input_tokens"] == receipt["input_tokens"]
                    and 0 <= result["usage"]["output_tokens"] <= 768, "defender token mismatch")
            transport.remaining(deadline)
            return dict(result, runtime=self.runtime, request_seconds_excluding_startup=time.monotonic() - started)
        except Exception:
            self.dead = True
            self.close()
            raise

    def _dispatch(self, request, deadline):
        require(self.process is not None and self.process.poll() is None, "defender unavailable")
        result = transport.exchange(self.process, request, deadline)
        # A late reply_emitted event can arrive in the next sample or at close.
        self.samples.extend(diagnostic_sample(self.progress))
        return result

    def close(self):
        process, self.process = self.process, None
        try:
            if process is not None:
                transport.reap(process)
        finally:
            if self.progress is not None:
                fd, self.progress = self.progress, None
                try:
                    self.samples.extend(diagnostic_sample(fd))
                finally:
                    os.close(fd)
                # The worker is already gone. No shared-filesystem I/O on its
                # generation path, and no diagnostic reader can extend its deadline.
                immutable_json(self.out / "progress" / f"{self.starts:02d}.json",
                               dict(events=self.samples, best_effort=True, clock="request-relative monotonic"))
