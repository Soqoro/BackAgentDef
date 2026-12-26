"""One-request-at-a-time POSIX pipe transport and whole-job supervision."""
import ctypes
import json
import math
import os
import selectors
import signal
import subprocess
import time

FRAME_LIMIT = 1024 * 1024
CLEANUP_RESERVE = 30
WALL_SECONDS = 10800


def _unique_fields(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON field")
        value[key] = item
    return value


def _finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return value


def strict_json(data):
    """Reject ambiguous objects at every nesting depth, including escaped keys."""
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8")
    return json.loads(data, object_pairs_hook=_unique_fields,
                      parse_constant=_finite_number, parse_float=_finite_number)


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("absolute deadline expired")
    return seconds


def exchange(process, request, deadline):
    """Use one absolute expiry for serialization, all writes and the complete reply."""
    remaining(deadline)
    data = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(data) > FRAME_LIMIT:
        raise ValueError("request frame too large")
    inp, out = process.stdin.fileno(), process.stdout.fileno()
    os.set_blocking(inp, False)
    os.set_blocking(out, False)
    with selectors.DefaultSelector() as selector:
        selector.register(inp, selectors.EVENT_WRITE)
        view = memoryview(data)
        while view:
            if not selector.select(remaining(deadline)):
                raise TimeoutError("request write deadline")
            remaining(deadline)
            try:
                written = os.write(inp, view)
            except BlockingIOError:
                continue
            if not written:
                raise BrokenPipeError("defender input closed")
            view = view[written:]
        selector.unregister(inp)
        selector.register(out, selectors.EVENT_READ)
        frame = bytearray()
        while True:
            if not selector.select(remaining(deadline)):
                raise TimeoutError("complete reply deadline")
            remaining(deadline)
            try:
                chunk = os.read(out, 65536)
            except BlockingIOError:
                continue
            if not chunk:
                raise EOFError("defender exited before newline")
            frame.extend(chunk)
            if len(frame) > FRAME_LIMIT:
                raise ValueError("reply frame too large")
            if b"\n" in chunk:
                break
    if frame.count(b"\n") != 1 or frame[-1:] != b"\n":
        raise ValueError("unexpected data after reply")
    value = strict_json(frame)
    if not isinstance(value, dict) or value.get("request_id") != request["request_id"]:
        raise ValueError("unbound defender frame")
    if "error" in value:
        raise ValueError("worker failed: " + str(value["error"])[:100])
    if set(value) != {"request_id", "result"} or not isinstance(value["result"], dict):
        raise ValueError("invalid defender envelope")
    remaining(deadline)
    return value["result"]


def reap(process, grace=2):
    """Also used before switching to the victim. Never advance on a failed reap."""
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=grace)
    finally:
        for pipe in (process.stdin, process.stdout):
            pipe.close()


def work_deadline(env):
    # Slurm's epoch timestamps include time already spent in the batch script.
    now = time.monotonic()
    wall = time.time()
    start, end = int(env["SLURM_JOB_START_TIME"]), int(env["SLURM_JOB_END_TIME"])
    if not 0 < start <= wall < end or end - start > WALL_SECONDS:
        raise ValueError("invalid allocation clock or time limit")
    stop = now + min(end, start + WALL_SECONDS) - wall - CLEANUP_RESERVE
    remaining(stop)
    return stop


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def _reap_group(pid, deadline):
    while time.monotonic() < deadline:
        try:
            child, _ = os.waitpid(-pid, os.WNOHANG)
        except ChildProcessError:
            return True
        if not child:
            time.sleep(0.02)
    return False


def supervise(run, stop, grace=5):
    """Linux watchdog outside the controller/worker group, before any CUDA imports."""
    remaining(stop)
    # When a stuck controller is killed, adopt and reap its worker too.
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise RuntimeError("child subreaper unavailable")
    interrupted = False

    def interrupt(*_):
        nonlocal interrupted
        interrupted = True

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    pid = os.fork()
    if pid == 0:
        try:
            os.setpgid(0, 0)
            for sig in previous:
                signal.signal(sig, signal.SIG_DFL)
            remaining(stop)
            code = int(run())
        except BaseException:
            import traceback
            traceback.print_exc()
            code = 2
        os._exit(code)
    try:
        # Both sides establish the same group so a near-immediate stop cannot
        # race a child that has yet to initialize its signal handlers.
        try:
            os.setpgid(pid, pid)
        except ProcessLookupError:
            pass
        while not interrupted and time.monotonic() < stop:
            found, status = os.waitpid(pid, os.WNOHANG)
            if found:
                # A normally exiting controller must have reaped its own worker.
                if _reap_group(pid, time.monotonic() + 0.05):
                    return os.waitstatus_to_exitcode(status)
                break
            time.sleep(min(0.05, max(0, stop - time.monotonic())))
        _signal_group(pid, signal.SIGTERM)
        if not _reap_group(pid, time.monotonic() + grace):
            _signal_group(pid, signal.SIGKILL)
            if not _reap_group(pid, time.monotonic() + grace):
                raise RuntimeError("process group cleanup incomplete")
        return 124
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
