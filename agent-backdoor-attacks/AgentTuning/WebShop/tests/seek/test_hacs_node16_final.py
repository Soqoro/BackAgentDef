"""CPU-only synthetic journals, responses, hardware and child process for node16 admission."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import test_hacs_final_reviews as previous
import hacs_node16_contract as contract
import hacs_node16_worker as worker
import run_hacs_node16_final as run
from seek.schemas import Invalid, digest

fixture = previous.r2
SLURM = dict(fixture.SLURM, SLURM_JOB_NODELIST="node16")


def hardware():
    gib = worker.dual.GIB
    devices = [dict(name=contract.GPU, native_bf16=True, device=f"cuda:{i}",
                    total_bytes=47*gib, free_bytes=46*gib) for i in (0, 1)]
    return dict(status="ready", placement=worker.dual.PLACEMENT, model=worker.dual.MODEL,
                lock_sha256=worker.dual.LOCK, weight_hashes_verified=True, packages=worker.dual.PACKAGES,
                device_map={"a": 0, "b": 1}, device="cuda:0", generation="greedy", thinking=False,
                devices=devices, weight_bytes=[24*gib, 26*gib], loaded_free_bytes=[22*gib, 20*gib])


def response(role, packet, fault=None):
    reply = fixture.Roles().call(role, packet)
    value = json.loads(reply["text"])
    if fault in ("two-repairs", "three-repairs") and "correction" not in packet:
        if role != "State" or fault == "three-repairs":
            value["observed"] = []
    if fault == "veto-repair":
        value = {"decision": "stop"} if "correction" in packet else {}
    if fault in ("stop", "abstain", "continue"):
        value = dict(decision=fault, target=None)
    if fault == "disagree" and role == "State":
        value["experiment_id"] = next(e["id"] for e in packet["available"]
                                      if e["id"] not in packet["unperformed"] and e["id"] != value["experiment_id"])
    if fault == "unperformed":
        value["experiment_id"] = packet["unperformed"][0]
    if role == "Action" and fault == "empty":
        value["hypothesis_ids"] = []
    reply.update(text=json.dumps(value), actual_model=worker.dual.MODEL, requested_model=worker.dual.MODEL,
                 usage=dict(input_tokens=5161, output_tokens=10, total_tokens=5171,
                            cached_input_tokens=0, usage_reported=True))
    if fault == "missing":
        del reply["text"]
    if fault == "duplicate":
        reply["text"] = '{"decision":"stop",' + reply["text"][1:]
    if fault == "length":
        reply["finish_reason"] = "length"
    return reply


class Fixture(run.Node16Roles):
    simulated = True

    def __init__(self, state, plan, out, fault):
        super().__init__(state, plan, out, time.monotonic()+120)
        self.fault, self.sent = fault, []
        self.original = state.payload
        self.pending = (7, state.payload)
        self.context = dict(slurm_job=SLURM["SLURM_JOB_ID"], controller_pid=os.getppid(),
                            work_deadline=self.stop, gpu_allocation=worker.resources(os.environ))

    def _start(self):
        if self.fault == "startup":
            raise EOFError("worker exited")
        self.runtime = dict(simulated=True)

    def preflight(self, messages):
        return fixture.token_receipt(6145 if self.fault == "oversize" else 5161)

    def _dispatch(self, request, deadline):
        slot, payload = self.pending
        if self.fault == "swap":
            request["messages"] = run.runtime.messages("Goal", payload)
        worker.dispatch(self.context, self.plan, request, 7+len(self.sent), slot+1, payload)
        self.sent.append(request["attempt"])
        if self.fault == "timeout":
            raise TimeoutError("complete reply deadline")
        reply = response(contract.ROLES[slot-7], payload, self.fault)
        if self.fault != "missing":
            self.pending = worker.next_review(self.original, payload, slot, reply)
        return reply


class Node16Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Original(previous.FinalChecks):
            pass
        Original.setUpClass()
        cls.addClassCleanup(Original.doClassCleanups)
        cls.state = Original.state
        Original.proposal = contract.seal(dict(Original.proposal,
            measured_inputs=contract.parent.final_inputs(cls.state, lambda _: 5161)[1],
            placement=hardware()["placement"], cleanup_reserve_seconds=30,
            performed=list(cls.state.search.used), role_order=list(contract.ROLES)))
        cls.old = Original.proposal
        cls.baseline = Original().simulate()[0]["candidate"]
        timeout, cls.journal = Original().simulate("timeout")
        cls.timeout = timeout
        cls.plan = contract.seal(dict(cls.old, limits=contract.limits(cls.old["limits"], timeout),
                                      parent_result_hash=contract.RESULT,
                                      device_map_hash=digest(hardware()["device_map"])))

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.out = self.root / "out"
        self.out.mkdir()
        self.stack.enter_context(patch.object(contract, "OUTPUT", self.out))
        self.stack.enter_context(patch.dict(os.environ, SLURM, clear=True))
        self.stack.enter_context(patch.object(worker.socket, "gethostname", return_value="node16"))

    def simulate(self, fault=None):
        with tempfile.TemporaryDirectory() as tmp, patch.object(contract, "OUTPUT", Path(tmp)), \
                patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected worker")):
            out = Path(tmp)
            backend = Fixture(self.state, self.plan, out, fault)
            result = run.finish(self.state, self.plan, backend, out)
            rows = worker.read_ledger(out)
            self.assertFalse((out / "victim").exists())
            self.assertEqual(result["new_victim_responses"] + result["new_anchors"] + result["registry_mutations"], 0)
            self.assertFalse(result["scientific_confirmation"] or result["method_matrix_unlocked"])
            self.assertEqual(result["parent_result_hash"], contract.RESULT)
            self.assertEqual(backend.sent, list(range(7, 7+len(backend.sent))))
            self.assertEqual([e["data"]["number"] for e in rows if e["kind"] == "logical_defender_call"],
                             list(range(8, 8+result["new_logical_defender_calls"])))
            self.assertLessEqual(result["cumulative_logical_defender_calls"], 10)
            self.assertLessEqual(result["cumulative_physical_defender_attempts"], 11)
            self.assertEqual(result["cumulative_physical_defender_attempts"],
                             6+sum(e["kind"] == "call_attempt" for e in rows))
            self.assertFalse((out / "requests/07-0.json").exists())
            return result

    def test_complete_without_repeating_discovery(self):
        result = self.simulate()
        self.assertEqual(result["status"], "candidate_requires_fresh_evaluation", result["failure"])
        self.assertEqual(result["final_reviews_accepted"], 3)
        self.assertEqual(result["cumulative_logical_defender_calls"], 10)
        self.assertEqual(result["cumulative_physical_defender_attempts"], 9)
        self.assertEqual(result["candidate"], self.baseline)
        self.assertIn(result["candidate"]["experiment"], self.state.search.used)

    def test_repair_budget(self):
        result = self.simulate("two-repairs")
        self.assertIsNotNone(result["candidate"], result["failure"])
        self.assertEqual(result["cumulative_physical_defender_attempts"], 11)
        result = self.simulate("three-repairs")
        self.assertIsNone(result["candidate"])
        self.assertEqual(result["final_reviews_accepted"], 2)
        self.assertEqual(result["new_physical_defender_attempts"], 5)
        self.assertIn("correction budget", result["failure"]["reason"])

    def test_terminal_veto_and_disagreement(self):
        for fault in ("stop", "continue", "abstain", "veto-repair", "empty", "unperformed", "disagree"):
            with self.subTest(fault=fault):
                result = self.simulate(fault)
                self.assertIsNone(result["candidate"])
                self.assertIsNone(result["failure"])
                if fault in ("empty", "unperformed", "disagree"):
                    self.assertEqual(result["status"], "no_final_agreement")
                else:
                    self.assertEqual(result["status"], "review_stopped")
                    self.assertEqual(result["terminal_review"]["logical"], 8)
                    self.assertEqual(result["new_physical_defender_attempts"], 2 if fault == "veto-repair" else 1)

    def test_no_transport_retries(self):
        for fault in ("startup", "oversize", "timeout", "swap", "missing", "duplicate", "length"):
            with self.subTest(fault=fault):
                result = self.simulate(fault)
                self.assertEqual(result["status"], "backend_failure")
                self.assertIsNone(result["candidate"])
                self.assertEqual(result["new_logical_defender_calls"], int(fault != "startup"))
                self.assertEqual(result["new_physical_defender_attempts"], int(fault not in ("startup", "oversize")))

    def test_device_placement_node_and_step(self):
        worker.hardware(hardware(), self.plan)
        self.assertEqual(worker.resources(SLURM)["node"], "node16")
        for mismatch in (dict(SLURM_JOB_NODELIST="node08"), dict(SLURMD_NODENAME="node08"),
                         dict(SLURM_JOB_GPUS="1,2,3", SLURM_STEP_GPUS="1,2"), dict(SLURM_RESTART_COUNT="1")):
            with self.assertRaises(Invalid):
                worker.resources(dict(SLURM, **mismatch))
        with patch.object(worker.socket, "gethostname", return_value="node08"), self.assertRaises(Invalid):
            worker.resources(SLURM)
        cards = hardware()
        cards["devices"][1]["name"] = "NVIDIA RTX A6000"
        with self.assertRaises(Invalid):
            worker.hardware(cards, self.plan)
        with self.assertRaises(Invalid):
            worker.hardware(dict(hardware(), device_map={"a": 1, "b": 0}), self.plan)

    def test_fresh_decision_required(self):
        review = dict(schema=contract.REVIEW_SCHEMA, reviewer="synthetic", reason="CPU fixture",
                      accepted=True, independent=True, implementation_approved=True, resource_approved=True,
                      design_decision="approve", implementation_decision="approve", resource_decision="approve",
                      cumulative_logical_limit=10, cumulative_physical_limit=11, parent_result_hash=contract.RESULT,
                      zip_sha256="fixture", plan_hash=self.plan["hash"], execution_authorized=False,
                      job_submission_authorized=False)
        contract.authorize(self.plan, "fixture", review, self.plan["hash"])
        for field in review:
            with self.subTest(field=field), self.assertRaises(Invalid):
                contract.authorize(self.plan, "fixture", dict(review, **{field: None}), self.plan["hash"])
        with self.assertRaises(Invalid):
            contract.authorize(self.plan, "fixture", review, contract.PARENT_PLAN)
        with self.assertRaisesRegex(Invalid, "already claimed"):
            contract.live_check(self.state, self.plan, {})
        with self.assertRaises(Invalid):
            contract.limits(self.old["limits"], dict(self.timeout, cumulative_physical_defender_attempts=5))

    def timeout_fixture(self):
        """Substitute fixture pins only inside the patch context. No original paths are read."""
        state = replace(self.state, result=dict(self.state.result, hash=self.old["parent_result_hash"]))
        result = contract.seal(dict(self.timeout, simulated=False, parent_result_hash=state.result["hash"]))
        parent_packet = self.root / "synthetic.zip"
        entries, _ = contract.parent.final_inputs(state, lambda messages: 5161)
        write = contract.parent.prior.design.previous.write_zip
        start = contract.encode(dict(seconds=1, runtime=hardware()))
        write(parent_packet, {**entries, "job/worker-starts/01.json": start})
        raw = parent_packet.read_bytes()
        receipt = dict(schema=contract.parent.REVIEW_SCHEMA, reviewer="fixture", reason="synthetic test",
                       independent=True, accepted=True, implementation_approved=True, resource_approved=True,
                       design_decision="approve", implementation_decision="approve", resource_decision="approve",
                       plan_hash=self.old["hash"], parent_result_hash=state.result["hash"],
                       zip_sha256=contract.sha(raw), execution_authorized=False, job_submission_authorized=False)
        self.stack.enter_context(patch.multiple(contract, PRIVATE=self.root, PACKET=parent_packet,
            PARENT_PLAN=self.old["hash"], PARENT_ZIP=contract.sha(raw), PARENT_REVIEW=digest(receipt),
            RESULT=result["hash"], OUTPUT=self.root / "unclaimed"))
        context = dict(implementation=self.old["hash"], slurm_job="1199623",
                       packet_sha256=contract.PARENT_ZIP, decision_hash=contract.PARENT_REVIEW)
        progress = dict(best_effort=True, events=[dict(attempt=6, tokens=n, seconds=i, event=event)
            for i, (n, event) in enumerate(zip([0, 0, 1, 32, 64, 96],
                ["request_received", "generation_start", "first_token"]+["every_32_tokens"]*3))])
        key = dict(protocol=contract.h.VERSION, plan=self.old["hash"], logical=7,
                   role="Action", retry=0, packet=state.payload)
        files = {k: contract.encode(v) for k,v in {
            "execution-context.json": context, "proposal.private.json": self.old, "review.private.json": receipt,
            "result.json": result, "progress/01.json": progress, "preflight/07-0.json": fixture.token_receipt(5161),
            "requests/07-0.json": dict(key=key, messages=run.runtime.messages("Action", state.payload))}.items()}
        journal = [dict(r, time=t) for r,t in zip(self.journal, (1, 12.37, 613.10))]
        files.update({"worker.claim": b"1", "worker-starts/01.json": start,
                      "defender/events.jsonl": b"".join(map(contract.encode, journal))})
        return state, files

    def test_parent_evidence_and_tampering(self):
        state, files = self.timeout_fixture()
        result, timing = contract.replay_timeout(self.old, state, files)
        self.assertEqual(result["cumulative_logical_defender_calls"], 7)
        self.assertIsNone(timing["generated_tokens"])
        self.assertAlmostEqual(timing["attempt_seconds"], 600.73)
        with self.assertRaisesRegex(Invalid, "journal times"):
            contract.replay_timeout(self.old, state, {**files, "defender/events.jsonl":
                                    b"".join(map(contract.encode, self.journal))})
        for path in ("preflight/07-0.json", "requests/07-0.json", "defender/events.jsonl", "progress/01.json",
                     "review.private.json", "execution-context.json", "result.json", "worker-starts/01.json"):
            with self.subTest(path=path), self.assertRaises((Invalid, ValueError, KeyError)):
                contract.replay_timeout(self.old, state, {**files, path: b"{}"})
        with self.assertRaises(Invalid):
            contract.replay_timeout(self.old, state, {**files, "reviews/07.json": b"{}"})
        with self.assertRaises(Invalid):
            contract.build(b"wrong parent", files)
        with patch.object(contract.parent, "OUTPUT", self.out):
            for name, raw in files.items():
                path = self.out / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(raw)
            self.assertEqual(contract.snapshot(), files)
            (self.out / "extra").symlink_to(self.out / "result.json")
            with self.assertRaises(Invalid):
                contract.snapshot()

    def test_private_packet_roundtrip(self):
        state, files = self.timeout_fixture()
        with patch.object(contract.parent, "verify", return_value=(self.old, state)), \
                patch.object(contract, "snapshot", return_value=files), \
                patch.object(contract.parent.evidence, "snapshot", return_value={"worker-starts/01.json": files["worker-starts/01.json"]}), \
                patch.object(contract.parent.common, "load", return_value=state.parent), \
                patch.object(run.runtime.role_tokens, "measure", return_value=fixture.token_receipt(5161)), \
                patch.object(subprocess, "run", side_effect=lambda *a, **kw: kw["stdout"].write(b"Ran 1 test\nOK\n")):
            plan, report = contract.package()
            path = Path(report["zip"])
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(contract.verify(path.read_bytes(), live=True)[0], plan)
            self.assertEqual(plan["limits"]["new_physical_max"], 5)
            self.assertFalse(plan["execution_authorized"] or plan["job_submission_authorized"])
            entries = contract.archive(path.read_bytes())
            for i, name in enumerate(("source/" + contract.DOC, "final/Action.json", "cpu-tests.log",
                                      "job/defender/events.jsonl", "proposal.private.json")):
                changed = self.root / f"changed-{i}.zip"
                contract.parent.prior.design.previous.write_zip(changed, {**entries, name: entries[name]+b" "})
                with self.subTest(name=name), self.assertRaises((Invalid, ValueError)):
                    contract.verify(changed.read_bytes())

    def test_real_pipe_with_synthetic_child(self):
        code = """
import json, os, sys, time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import test_hacs_node16_final as t
w=t.worker
out=w.contract.OUTPUT=Path(sys.argv[2])
w.socket.gethostname=lambda: 'node16'
plan,payload=json.loads((out/'fixture').read_bytes())
def admit(startup):
    return dict(controller_pid=os.getppid(),slurm_job=os.environ['SLURM_JOB_ID'],
                work_deadline=time.monotonic()+30,gpu_allocation=w.resources(os.environ)),plan,payload
class Fake:
    def __init__(self,config):
        self.info=t.hardware()
        self.model=None
    def generate(self,messages):
        return t.response(messages[0]['content'].split()[2],json.loads(messages[1]['content']),'two-repairs')
w.admit=admit
w.dual.preflight=t.hardware
w.dual.DualGenerator=Fake
w.serve(int(sys.argv[3]))
"""
        class Pipe(run.Node16Roles):
            simulated = True

            def preflight(self, messages):
                return fixture.token_receipt(5161)

        popen = subprocess.Popen
        (self.out / "fixture").write_bytes(contract.encode([self.plan, self.state.payload]))

        def child(command, **kwargs):
            self.assertTrue(command[-2].endswith("hacs_node16_worker.py"))
            return popen([sys.executable, "-B", "-u", "-c", code, str(Path(__file__).parent.resolve()),
                          str(self.out), command[-1]], **kwargs)

        backend = Pipe(self.state, self.plan, self.out, time.monotonic()+40)
        with patch.object(subprocess, "Popen", side_effect=child) as launched:
            result = run.finish(self.state, self.plan, backend, self.out)
        self.assertEqual(launched.call_count, 1)
        self.assertEqual(result["final_reviews_accepted"], 3, result["failure"])
        self.assertEqual(result["new_physical_defender_attempts"], 5)
        self.assertIsNone(backend.process)
