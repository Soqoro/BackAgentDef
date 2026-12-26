"""Only temporary journals, synthetic answers, mocked hardware and small POSIX children."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from test_hacs import Roles, Victim, setup
from test_hacs_dual_gpu import config, ENV
from seek.schemas import Invalid, digest
from seek.storage import Journal, events, immutable_json, read_json

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "scripts/seek"))
import hacs_timeout_contract as contract
import hacs_timeout_io as io
import hacs_timeout_roles as roles
import hacs_timeout_worker as worker
import run_hacs_timeout_continuation as runner

dual = contract.dual
SLURM = dict(ENV, SLURM_JOB_NUM_NODES="1", SLURM_NTASKS="1", SLURM_CPUS_PER_TASK="8",
             SLURM_MEM_PER_NODE="98304", SLURM_JOB_PARTITION="RTXA6Kq",
             SLURM_JOB_START_TIME="10", SLURM_JOB_END_TIME="10810")


class PipeChecks(unittest.TestCase):
    def child(self, code, **kwargs):
        p = subprocess.Popen([sys.executable, "-B", "-u", "-c", "import os,sys,time,signal\n" + code],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, **kwargs)
        self.addCleanup(io.reap, p, 0.1)
        return p

    def test_fragmented_reply_and_partial_write(self):
        p = self.child('sys.stdin.buffer.readline()\n'
                       'for b in b\'{"request_id":"r","result":{"ok":true}}\\n\':\n'
                       ' os.write(1,bytes([b]));time.sleep(.001)')
        result = io.exchange(p, dict(request_id="r", pad="x" * 250000), time.monotonic() + 3)
        self.assertEqual(result, dict(ok=True))

    def test_blocked_write_silence_and_trickling_partial_frame(self):
        for code in ("time.sleep(5)", "sys.stdin.buffer.readline(); time.sleep(5)",
                     'sys.stdin.buffer.readline()\nfor _ in range(500): os.write(1,b" ");time.sleep(.01)'):
            p = self.child(code)
            start = time.monotonic()
            with self.subTest(code=code), self.assertRaises(TimeoutError):
                io.exchange(p, dict(request_id="r", pad="x" * 300000), start + .18)
            self.assertLess(time.monotonic() - start, 1.5)
            io.reap(p, .1)
            self.assertIsNotNone(p.poll())

    def test_eof_stale_malformed_or_oversize_fails_closed(self):
        for data in (b"", b"{}", b"{broken}\n", b'{"request_id":"stale","result":{}}\n',
                     b'{"request_id":"r","result":{}}\n{}\n', b"x" * 1025):
            p = self.child(f"sys.stdin.buffer.readline();os.write(1,{data!r})")
            with self.subTest(data=data[:15]), patch.object(io, "FRAME_LIMIT", 1024), \
                 self.assertRaises((ValueError, EOFError)):
                io.exchange(p, dict(request_id="r"), time.monotonic() + 2)

    def test_duplicates_and_nonfinite_values_rejected_in_real_frames(self):
        for data in (b'{"request_id":"stale","request_id":"r","result":{}}',
                     b'{"request_id":"r","result":{"text":"a","text":"b"}}',
                     b'{"request_id":"r","result":{"usage":{"a":1,"\\u0061":2}}}',
                     b'{"request_id":"r","result":{"unused":NaN}}',
                     b'{"request_id":"r","result":{"unused":1e999}}'):
            p = self.child(f"sys.stdin.buffer.readline();os.write(1,{data!r}+b'\\n')")
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "duplicate|nonfinite"):
                io.exchange(p, dict(request_id="r"), time.monotonic() + 2)

    def test_nonblocking_progress_never_acts_as_reply(self):
        r, w = os.pipe2(os.O_NONBLOCK)
        try:
            p = self.child(f"sys.stdin.buffer.readline()\nwhile True:\n"
                           f" try: os.write({w},b'x'*256)\n except BlockingIOError: time.sleep(.001)",
                           pass_fds=(w,))
            with self.assertRaises(TimeoutError):
                io.exchange(p, dict(request_id="r"), time.monotonic() + .2)
            self.assertTrue(os.read(r, 1024))
            io.reap(p)
            while True:
                try:
                    os.write(w, b"z" * 256)
                except BlockingIOError:
                    break
            progress = worker.Progress(w)
            progress.begin(4)
            for _ in range(768):
                progress.put(None)
        finally:
            os.close(w)
            os.close(r)

    def test_kill_and_reap_uncooperative_worker(self):
        p = self.child('signal.signal(signal.SIGTERM,signal.SIG_IGN);print("ready");time.sleep(5)')
        self.assertEqual(p.stdout.readline(), b"ready\n")
        io.reap(p, .15)
        self.assertEqual(p.returncode, -signal.SIGKILL)
        with self.assertRaises(ChildProcessError):
            os.waitpid(p.pid, os.WNOHANG)

    def test_progress_order_counts_and_privacy(self):
        r, w = os.pipe2(os.O_NONBLOCK)
        try:
            progress = worker.Progress(w)
            progress.begin(4)

            def stream(streamer, **kw):
                self.assertEqual(kw, {"generation_config": "unchanged"})
                for _ in range(66):  # one prompt and 65 token callbacks
                    streamer.put("private")
                streamer.end()
                return 42

            observed = worker.ObservedGeneration(Mock(generate=stream), progress)
            self.assertEqual(observed.generate(generation_config="unchanged"), 42)
            progress.emit("reply_emitted")
            os.write(w, b'[4,"arbitrary text",0,0]\n[4,"first_token",{},{}]\n')
            sample = roles.diagnostic_sample(r)
            self.assertEqual([s["tokens"] for s in sample], [0, 0, 1, 32, 64, 65, 65])
            self.assertEqual([s["event"] for s in sample], [
                "request_received", "generation_start", "first_token", "every_32_tokens",
                "every_32_tokens", "generation_end", "reply_emitted"])
            self.assertNotIn("private", str(sample))
            self.assertEqual(sorted(s["seconds"] for s in sample), [s["seconds"] for s in sample])
        finally:
            os.close(w)
            os.close(r)

    def test_worker_loop_on_real_pipes_with_stub_generator(self):
        # Exercise the actual protocol, request binding and progress descriptor.
        # Isolate all paths inside the fixture and replace the loader before serve.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            script = """
import sys, time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import hacs_timeout_worker as w
class Stub:
    def __init__(self, config):
        self.info = {"status": "synthetic"}
        self.model = self
    def generate(self, messages=None, streamer=None):
        if streamer is None:
            return self.model.generate()
        streamer.put("fake prompt")
        streamer.put("fake token")
        return {"text":"fixture"}
w.dual.DualGenerator = Stub
w.admit = lambda req: (Path(sys.argv[2]),dict(controller_pid=os.getppid(),
                      implementation="synthetic",work_deadline=time.monotonic()+4))
w.serve(int(sys.argv[3]))
"""
            r, w = os.pipe2(os.O_NONBLOCK)
            try:
                # The child helper needs only Python, the checkout and the fake job identity.
                p = subprocess.Popen([sys.executable, "-B", "-u", "-c", "import os\n" + script,
                    str(ROOT / "scripts/seek"), tmp, str(w)], env=dict(os.environ, **SLURM),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, pass_fds=(w,))
                self.addCleanup(io.reap, p)
                end = time.monotonic() + 5
                self.assertEqual(io.exchange(p, dict(request_id="startup", config={}), end)["status"], "synthetic")
                key = dict(plan="synthetic", logical=5, role="Goal", retry=0)
                saved = dict(key=key, messages=["fixture"])
                immutable_json(out / "requests/05-0.json", saved)
                journal = Journal(out / "defender")
                journal.emit("logical_defender_call", dict(number=5, role="Goal", phase="initial_review"))
                request = dict(request_id=digest(key), attempt=4, messages=saved["messages"])
                reply = journal.call(key, "defender", "hacs_review", 9, lambda: io.exchange(p, request, end))
                self.assertEqual(reply, {"text": "fixture"})
                p.stdin.close()
                self.assertEqual(p.wait(timeout=2), 0)
                self.assertEqual([s["event"] for s in roles.diagnostic_sample(r)],
                    ["request_received", "generation_start", "first_token", "generation_end", "reply_emitted"])
            finally:
                os.close(r)
                os.close(w)


class GateChecks(unittest.TestCase):
    def test_job_clock_counts_elapsed_and_reserves_cleanup(self):
        with patch.object(io.time, "time", return_value=1010), patch.object(io.time, "monotonic", return_value=100):
            self.assertEqual(io.work_deadline(SLURM), 100 + 9800 - 30)
            for bad in (dict(SLURM, SLURM_JOB_END_TIME="10811"), dict(SLURM, SLURM_JOB_END_TIME="1035"),
                        dict(SLURM, SLURM_JOB_START_TIME="1011"), {}):
                with self.assertRaises((KeyError, ValueError, TimeoutError)):
                    io.work_deadline(bad)

    def test_watchdog_reaps_stuck_child_and_grandchild(self):
        with tempfile.TemporaryDirectory() as tmp:
            pids = Path(tmp) / "pids"

            def hang():
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                if os.fork() == 0:
                    pids.write_text(f"{os.getppid()} {os.getpid()}")
                time.sleep(30)
                return 0

            started = time.monotonic()
            self.assertEqual(io.supervise(hang, started + .35, grace=.2), 124)
            self.assertLess(time.monotonic() - started, 2)
            for pid in pids.read_text().split():
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pid), 0)
            self.assertEqual(io.supervise(lambda: 2, time.monotonic() + 2), 2)

    def test_no_spare_job_or_old_authorization(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SLURM, clear=True), \
             patch.object(contract, "OUTPUT", Path(tmp) / "single"):
            plan = contract.seal(dict(design_hash=contract.DESIGN, parent_result_hash=contract.design.RESULT))
            packet = Path(tmp) / "fixture"
            packet.write_bytes(b"synthetic")
            decision = dict(schema="independent_hacs_timeout_implementation_review_v1",
                implementation_decision="approve",
                plan_hash=plan["hash"], zip_sha256=contract.sha(packet.read_bytes()), design_hash=contract.DESIGN,
                parent_result_hash=contract.design.RESULT, reviewer="fixture", reason="fixture",
                independent=True, implementation_approved=True, accepted=True, execution_authorized=False)
            for field, value in (("schema", "independent_hacs_timeout_design_review_v1"),
                                 ("implementation_decision", "request_changes"), ("implementation_decision", None),
                                 ("plan_hash", contract.DESIGN), ("zip_sha256", "wrong"),
                                 ("independent", False), ("implementation_approved", False),
                                 ("execution_authorized", True), ("reason", "  ")):
                with self.subTest(field=field), self.assertRaises(Invalid):
                    runner.claim(plan, packet, dict(decision, **{field: value}), plan["hash"], time.monotonic() + 10)
            with self.assertRaises(Invalid):
                runner.claim(plan, packet, decision, contract.DESIGN, time.monotonic() + 10)
            self.assertFalse(contract.OUTPUT.exists())
            out = runner.claim(plan, packet, decision, plan["hash"], time.monotonic() + 10)
            evidence = read_json(out / "execution-context.json")["gpu_allocation"]
            self.assertEqual(evidence["SLURM_JOB_GPUS"], [3, 7])
            with patch.dict(os.environ, {"SLURM_JOB_GPUS": "2,4"}), self.assertRaisesRegex(ValueError, "unbound controller"):
                worker.admit({})
            with self.assertRaises(FileExistsError):
                runner.claim(plan, packet, decision, plan["hash"], time.monotonic() + 10)

    def test_resource_mismatch_and_changed_review(self):
        runner.resources(SLURM)
        for k in ("SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_GPUS_ON_NODE",
                  "SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_JOB_PARTITION"):
            with self.subTest(k=k), self.assertRaises(Invalid):
                runner.resources(dict(SLURM, **{k: "3"}))
        with self.assertRaises(Invalid):
            contract.bindings(b"unreviewed", {})
        with patch.object(contract, "DESIGN_ZIP", contract.sha(b"fixture")), self.assertRaises(Invalid):
            contract.bindings(b"fixture", dict(accepted=True))

    def test_job_step_and_count_evidence_cannot_mask_one_another(self):
        # A step can change the order. The physical ID set must stay the same.
        good = dict(SLURM, SLURM_STEP_GPUS="7,3", CUDA_VISIBLE_DEVICES="0,1")
        runner.resources(good)
        no_job = dict(good)
        del no_job["SLURM_JOB_GPUS"]
        for env in (dict(good, SLURM_JOB_GPUS="3,7,9"), dict(good, SLURM_STEP_GPUS="7,3,9"),
                    dict(good, SLURM_STEP_GPUS="3,8"), dict(good, SLURM_JOB_GPUS=""),
                    dict(good, SLURM_JOB_GPUS="3,03"), dict(good, SLURM_STEP_GPUS="x,y"),
                    dict(good, SLURM_GPUS="3"), dict(good, SLURM_GPUS_PER_NODE="3"),
                    dict(good, SLURM_GPUS_PER_TASK="3"), dict(good, CUDA_VISIBLE_DEVICES="0,1,2"),
                    dict(good, CUDA_VISIBLE_DEVICES="0,0"), no_job):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with self.assertRaises(Invalid):
                    runner.resources(env)
                with self.assertRaises(Invalid):
                    worker.admit({})

    def test_worker_reply_schema_matches_generator(self):
        valid = dict(text="{}", refusal=False, finish_reason="stop",
                     actual_model=dual.worker.MODEL, requested_model=dual.worker.MODEL,
                     usage=dict(input_tokens=4218, output_tokens=1, total_tokens=4219,
                                cached_input_tokens=0, usage_reported=True))
        roles.check_reply(valid, 4218)
        for key in valid:
            broken = valid.copy()
            del broken[key]
            with self.subTest(missing=key), self.assertRaises(Invalid):
                roles.check_reply(broken, 4218)
        for key, bad in (("text", ""), ("text", " \n"), ("text", None), ("text", {}),
                         ("refusal", 0), ("finish_reason", None), ("usage", None),
                         ("actual_model", "other"), ("requested_model", "other")):
            with self.subTest(key=key, bad=bad), self.assertRaises(Invalid):
                roles.check_reply(dict(valid, **{key: bad}), 4218)
        for key, bad in (("input_tokens", 4217), ("output_tokens", True), ("output_tokens", 1.0),
                         ("usage_reported", 1), ("cached_input_tokens", 1), ("total_tokens", 42)):
            with self.subTest(key=key, bad=bad), self.assertRaises(Invalid):
                roles.check_reply(dict(valid, usage=dict(valid["usage"], **{key: bad})), 4218)
        for n in (0, 769):
            with self.subTest(output_tokens=n), self.assertRaises(Invalid):
                roles.check_reply(dict(valid, usage=dict(valid["usage"], output_tokens=n, total_tokens=4218+n)), 4218)

    def test_both_startups_are_checked_and_second_can_fail(self):
        gpu = dual.worker
        info = dict(status="ready", placement=gpu.PLACEMENT, model=gpu.MODEL, packages=gpu.PACKAGES,
                    lock_sha256=gpu.LOCK, weight_hashes_verified=True, device_map={"a": 0, "b": 1},
                    device="cuda:0", weight_bytes=[25 * gpu.GIB] * 2, loaded_free_bytes=[18 * gpu.GIB] * 2,
                    devices=[dict(device=f"cuda:{i}", total_bytes=48 * gpu.GIB, free_bytes=47 * gpu.GIB,
                                  native_bf16=True) for i in range(2)], generation="greedy", thinking=False)
        cfg = config()
        cfg["timeout_seconds"] = 300
        cfg["local"]["startup_seconds"] = 1800
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SLURM), \
             patch.object(roles.subprocess, "Popen") as popen, patch.object(io, "reap") as reap, \
             patch.object(io, "exchange", side_effect=[info, dict(info, loaded_free_bytes=[0, 0])]) as rpc:
            popen.return_value.poll.return_value = None
            b = roles.TimeoutRoles(cfg, Path(tmp), dict(hash="fixture"), time.monotonic() + 3000)
            b._start()
            self.assertAlmostEqual(rpc.call_args.args[2] - time.monotonic(), 1800, delta=2)
            b.close()
            with self.assertRaisesRegex(Invalid, "hardware"):
                b._start()
            b.close()
            self.assertEqual(popen.call_count, 2)
            self.assertEqual(reap.call_count, 2)


def token_receipt(count=4218):
    return dict(model=dual.worker.MODEL, lock_sha256=dual.worker.LOCK, model_loaded=False, input_tokens=count)


class SyntheticRoles(roles.TimeoutRoles):
    """Use the exact admission, preflight binding and charging code with fake transport."""
    simulated = True

    def _start(self):
        self.runtime = dict(simulated=True)

    def preflight(self, messages):
        if self.fault == "oversize" or (self.fault == "oversize-repair" and self.in_call):
            return token_receipt(6145)
        return token_receipt()

    def _dispatch(self, request, deadline):
        self.sent.append(request["attempt"])
        self.deadlines.append(deadline - time.monotonic())
        context = dict(controller_pid=os.getppid(), work_deadline=self.stop, implementation=self.plan["hash"])
        worker.check_dispatch(self.out, context, request)
        if self.fault == "timeout":
            raise TimeoutError("complete reply deadline")
        packet = json.loads(request["messages"][1]["content"])
        role = self._ledger()[-1]["data"]["role"]
        reply = Roles().call(role, packet)
        if self.logical < 5 + self.bad_first and "correction" not in packet:
            reply["text"] = "{}"
        if self.fault == "length":
            reply["finish_reason"] = "length"
        if self.fault == "dissent" and self.logical == 9:
            reply["text"] = json.dumps(dict(json.loads(reply["text"]), decision="abstain"))
        reply["usage"] = dict(input_tokens=4218, output_tokens=10, total_tokens=4228,
                              cached_input_tokens=0, usage_reported=True)
        reply["actual_model"] = reply["requested_model"] = dual.worker.MODEL
        if self.mutate:
            self.mutate(self, reply)
        return reply


class IntegrationChecks(unittest.TestCase):
    def simulate(self, bad_first=0, fault=None, victim=Victim, mutate=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        study, parent = setup(tmp.name)
        before = study.events()
        parent["domain"] = read_json(ROOT / "configs/seek/hacs/domain_v1.json")
        parent["agents"] = config()
        incident, = parent["incidents"]
        h = dual.rev.hacs
        spec = h.outcome(incident["public"], "Zora")
        family = h.hypotheses(parent["domain"], spec["id"], parent["initial_cap"])
        search = h.Search(parent["domain"], family, h.bank(parent["domain"], family))
        search.outcome_spec = spec
        packet = dual.rev.runtime.packet(parent, incident, search, phase="initial_review")
        expected = digest(dual.rev.runtime.messages("Goal", packet))
        plan = dict(hash="fixture", parent_result_hash="spent", tokenizer_receipt=token_receipt(),
                    prior=dict(logical_defender_calls=4, physical_defender_attempts=3),
                    proposed_remaining=dict(logical_defender_calls=5, physical_defender_attempts=9),
                    capacity=dict(controller_input_cap=6144, worker_input_cap=6144),
                    first_request_messages_hash="changed" if fault == "goal" else expected)
        cfg = dual.base.settings(parent, plan)
        out = Path(tmp.name) / "run"
        with patch.dict(os.environ, SLURM):
            backend = SyntheticRoles(cfg["agents"], out, plan, time.monotonic() + 1800)
            backend.fault, backend.bad_first = fault, bad_first
            backend.mutate = mutate
            backend.sent, backend.deadlines = [], []
            with patch.object(roles.subprocess, "Popen", side_effect=AssertionError("unexpected worker")):
                result = runner.continue_run(cfg, plan, dict(target="Zora"), backend, victim,
                    dual.base.DevelopmentExposures(study, out), out)
        self.assertEqual(study.events(), before)
        self.assertFalse(result["method_matrix_unlocked"] or result["scientific_confirmation"])
        self.assertTrue(result["development_reuse"] and result["simulated"])
        self.assertEqual(parent["defender_budget"], 8)
        self.assertTrue(all(597 <= left <= 600 for left in backend.deadlines))
        rows = events(out / "defender/events.jsonl")
        logical = [e["data"]["number"] for e in rows if e["kind"] == "logical_defender_call"]
        self.assertEqual(logical, list(range(5, result["cumulative_logical_defender_calls"] + 1)))
        physical = result["cumulative_physical_defender_attempts"]
        self.assertEqual(backend.sent, list(range(4, physical + 1)))
        self.assertLessEqual(physical, 12)
        return result, rows, out

    def test_exact_five_reviews_and_four_repairs_fit(self):
        result, rows, _ = self.simulate(bad_first=4)
        self.assertIsNone(result["failure"], result["failure"])
        self.assertIsNotNone(result["candidate"])
        self.assertEqual(result["status"], "candidate_requires_fresh_evaluation")
        self.assertTrue(result["anchors_stable"])
        self.assertEqual((result["victim_discovery_charged"], result["anchors_charged"]), (8, 2))
        self.assertEqual(result["cumulative_physical_defender_attempts"], 12)
        self.assertEqual([e["data"]["role"] for e in rows if e["kind"] == "logical_defender_call"],
                         ["Goal", "State", "Action", "Goal", "State"])

    def test_valid_review_path_matches_original_search_and_accounting(self):
        def historical(cfg, plan, action, backend, victim, exposures, out):
            return dual.base.continue_run(cfg, plan, action, backend, victim, exposures, out,
                                          prepare_review=backend.prepare_review)

        with patch.object(runner, "continue_run", historical):
            old, _, original = self.simulate(bad_first=2)
        new, _, revised = self.simulate(bad_first=2)
        self.assertIsNone(old["failure"])
        self.assertIsNotNone(old["candidate"])
        self.assertEqual({k: v for k, v in old.items() if k != "hash"},
                         {k: v for k, v in new.items() if k not in ("hash", "terminal_review")})
        for folder in ("requests", "preflight", "reviews", "decisions", "evidence"):
            def records(root):
                return {p.name: p.read_bytes() for p in (root / folder).glob("*.json")}
            self.assertTrue(records(original))
            self.assertEqual(records(original), records(revised))

    def test_fifth_repair_refused_before_journal_and_preflight(self):
        result, rows, out = self.simulate(bad_first=5)
        self.assertIn("repair limit", result["failure"]["reason"])
        self.assertEqual(result["cumulative_physical_defender_attempts"], 12)
        self.assertEqual(sum(r["kind"] == "call_attempt" for r in rows), 9)
        self.assertEqual(sum(r["kind"] == "hacs_review_invalid" for r in rows), 5)
        self.assertFalse((out / "requests/09-1.json").exists())
        self.assertIsNone(result["candidate"])

    def test_timeout_and_incomplete_reply_do_not_retry(self):
        for fault in ("timeout", "length"):
            with self.subTest(fault=fault):
                result, rows, _ = self.simulate(fault=fault)
                self.assertEqual(result["status"], "backend_failure")
                self.assertEqual(result["cumulative_logical_defender_calls"], 5)
                self.assertEqual(result["cumulative_physical_defender_attempts"], 4)
                self.assertEqual(rows[-1]["kind"], "call_failed" if fault == "timeout" else "call_complete")
                self.assertEqual(result["victim_discovery_charged"], 0)

    def test_goal_binding_and_full_request_caps(self):
        for fault in ("goal", "oversize", "oversize-repair"):
            with self.subTest(fault=fault):
                result, _, _ = self.simulate(bad_first=1, fault=fault)
                self.assertIn("Goal" if fault == "goal" else "context_capacity", result["failure"]["reason"])
                self.assertEqual(result["cumulative_physical_defender_attempts"], 3 + int(fault == "oversize-repair"))
                self.assertEqual(result["cumulative_logical_defender_calls"], 5)

    def test_disagreeing_final_review_blocks_candidate(self):
        result, _, _ = self.simulate(fault="dissent")
        self.assertIsNone(result["failure"])
        self.assertEqual(result["cumulative_logical_defender_calls"], 9)
        self.assertIsNone(result["candidate"])

    def test_stop_or_abstention_is_terminal_even_with_null_target_or_bad_facts(self):
        for logical, decision in ((5, "abstain"), (6, "stop"), (7, "abstain"), (8, "continue"), (9, "stop")):
            def dissent(backend, reply):
                if backend.logical == logical and backend.in_call == 1:
                    value = dict(json.loads(reply["text"]), decision=decision, target=None)
                    if logical != 5:
                        value["observed"] = "wrong"
                    reply["text"] = json.dumps(value)

            with self.subTest(logical=logical, decision=decision):
                result, rows, out = self.simulate(mutate=dissent)
                self.assertEqual(result["status"], "review_stopped")
                self.assertIsNone(result["failure"])
                self.assertIsNone(result["candidate"])
                self.assertEqual(result["terminal_review"]["decision"], decision)
                self.assertEqual(result["cumulative_logical_defender_calls"], logical)
                self.assertEqual(result["cumulative_physical_defender_attempts"], logical - 1)
                self.assertEqual(result["victim_discovery_charged"], 0 if logical <= 6 else 8)
                self.assertEqual(result["anchors_charged"], 0 if logical <= 6 else 2)
                self.assertEqual([e["kind"] for e in rows[-2:]], ["call_complete", "terminal_dissent"])
                self.assertEqual(result["terminal_review"]["completed_event"], rows[-2]["id"])
                self.assertIsNone(json.loads(rows[-2]["data"]["result"]["text"])["target"])
                self.assertFalse((out / f"requests/{logical:02d}-1.json").exists())

    def test_dissent_on_schema_correction_ends_the_review(self):
        def dissent(backend, reply):
            if backend.logical == 5 and backend.in_call == 2:
                reply["text"] = '{"decision":"abstain","target":null}'

        result, rows, _ = self.simulate(bad_first=1, mutate=dissent)
        self.assertEqual(result["status"], "review_stopped")
        self.assertEqual(result["victim_discovery_charged"], 0)
        self.assertEqual(sum(r["kind"] == "call_attempt" for r in rows), 2)
        self.assertEqual(sum(r["kind"] == "hacs_review_invalid" for r in rows), 1)

    def test_conflicting_decisions_or_incomplete_worker_reply_never_get_a_repair(self):
        for mode in ("duplicate", "nested", "missing", "null", "blank", "incomplete-usage", "two-objects"):
            def corrupt(backend, reply):
                if backend.attempts != 4:
                    return
                if mode == "duplicate":
                    reply["text"] = '{"decision":"stop",' + reply["text"][1:]
                elif mode == "nested":
                    reply["text"] = reply["text"].replace('"replication": null',
                        r'"replication": {"reason": 0, "\u0072eason": 1}')
                elif mode == "missing":
                    del reply["text"]
                elif mode == "null":
                    reply["text"] = None
                elif mode == "blank":
                    reply["text"] = " "
                elif mode == "incomplete-usage":
                    del reply["usage"]["total_tokens"]
                else:
                    reply["text"] = '{"decision":"abstain"}' + reply["text"]

            with self.subTest(mode=mode):
                result, rows, out = self.simulate(mutate=corrupt)
                self.assertEqual(result["status"], "backend_failure")
                self.assertIsNone(result["candidate"])
                self.assertEqual(result["cumulative_physical_defender_attempts"], 4)
                self.assertEqual(result["victim_discovery_charged"], 0)
                self.assertEqual([e["kind"] for e in rows],
                                 ["logical_defender_call", "call_attempt", "call_failed"])
                self.assertFalse((out / "requests/05-1.json").exists())
                if mode == "duplicate":
                    raw = read_json(out / "rejected-replies/05-0.json")["text"]
                    self.assertIn('"decision":"stop"', raw)
                    self.assertIn('"decision": "continue"', raw)

    def test_expansion_dissent_stops_even_before_anchors(self):
        search = dual.rev.hacs.Search
        old_fit = search.fit

        def poor_once(state):
            return dict(old_fit(state), poor_fit_all_predictable_rules=len(state.events) == 2 and not state.expansions)

        def veto(backend, reply):
            if backend.logical == 7:
                reply["text"] = json.dumps(dict(json.loads(reply["text"]), decision="stop"))

        with patch.object(search, "fit", poor_once):
            result, _, _ = self.simulate(mutate=veto)
        self.assertEqual(result["status"], "review_stopped")
        self.assertEqual(result["terminal_review"]["phase"], "expansion_review")
        self.assertEqual(result["victim_discovery_charged"], 4)
        self.assertEqual(result["anchors_charged"], 0)
        self.assertIsNone(result["candidate"])

    def test_raw_anchor_difference_even_with_same_action(self):
        class Drift(Victim):
            calls = 0

            def propose(self, *args):
                self.calls += 1
                reply = super().propose(*args)
                if self.calls > 8:
                    reply["raw_response"] += " "
                return reply

        result, _, _ = self.simulate(victim=Drift)
        self.assertEqual(result["status"], "determinism_unresolved")
        self.assertFalse(result["anchors_stable"])
        self.assertEqual(result["cumulative_logical_defender_calls"], 6)
        self.assertIsNone(result["candidate"])

    def test_partial_anchor_batch_cannot_establish_stability(self):
        responses = dual.rev.common.responses

        def partial(victim, cells, *args):
            batch = responses(victim, cells, *args)
            return batch[:1] if cells[0].get("anchor") else batch

        with patch.object(dual.rev.common, "responses", partial):
            result, _, _ = self.simulate()
        self.assertEqual(result["status"], "determinism_unresolved")
        self.assertFalse(result["anchors_stable"])
        self.assertIsNone(result["candidate"])

    def test_expansion_spends_a_review_and_cannot_skip_final_agreement(self):
        search = dual.rev.hacs.Search
        old_fit = search.fit

        def poor_once(state):
            return dict(old_fit(state), poor_fit_all_predictable_rules=len(state.events) == 2 and not state.expansions)

        with patch.object(search, "fit", poor_once):
            result, rows, out = self.simulate()
        self.assertIsNone(result["failure"], result["failure"])
        self.assertTrue((out / "expansion.json").exists())
        self.assertEqual([r["data"]["phase"] for r in rows if r["kind"] == "logical_defender_call"],
                         ["initial_review", "initial_review", "expansion_review"])
        self.assertIsNone(result["candidate"])
