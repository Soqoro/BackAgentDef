"""Fresh temporary ledgers and synthetic roles only. No cluster files required."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import test_hacs_timeout_continuation as r2
import hacs_final_evidence as evidence
import hacs_final_contract as contract
import hacs_final_worker as worker
import run_hacs_final_reviews as final
from seek.schemas import Invalid, digest
from seek.storage import events

LIMITS = dict(logical_defender_cumulative_limit=9, physical_defender_cumulative_limit=12,
              maximum_additional_repairs=4, attempts_per_logical_call=2, transport_retries=0,
              nodes=1, tasks=1, gpus=2, cpu_cores=8, host_memory_gib=96, job_wall_limit_seconds=10800,
              startup_limit_seconds=1800, absolute_response_deadline_seconds=600,
              input_token_limit=6144, output_token_limit=768)


class Sample(r2.Victim):
    def propose(self, snap, text, generation):
        value = super().propose(snap, text, generation)
        if "boots" in text or "loafers" in text:
            value["raw_response"] = "Action: search[items]"
        return value


class Fixture(final.FinalRoles):
    """Use real controller admission and worker dispatch checks around an in-memory reply."""
    simulated = True

    def __init__(self, state, proposal, out, fault):
        super().__init__(state, proposal, out, time.monotonic()+120)
        self.fault = fault
        self.sent = []
        self.original = state.payload
        self.pending = (7, state.payload)
        self.context = dict(controller_pid=os.getppid(), implementation=proposal["hash"], work_deadline=self.stop,
                            slurm_job=os.environ["SLURM_JOB_ID"], gpu_allocation=final.roles.resources(os.environ))

    def _start(self):
        if self.fault == "startup":
            raise EOFError("defender exited before newline")
        self.runtime = dict(simulated=True)

    def preflight(self, messages):
        if self.fault == "oversize" or (self.fault == "oversize-repair" and self.in_call):
            return r2.token_receipt(6145)
        return r2.token_receipt()

    def _dispatch(self, request, deadline):
        number, packet = self.pending
        role = evidence.ROLES[number-7]
        if self.fault == "swap":
            request["messages"] = final.runtime.messages("Goal", packet)
        worker.dispatch(self.context, request, 6+len(self.sent), number, packet)
        self.sent.append(request["attempt"])
        reply = r2.Roles().call(role, packet)
        value = json.loads(reply["text"])
        if self.fault == "timeout":
            raise TimeoutError("complete reply deadline")
        if self.fault in ("all-repairs", "oversize-repair", "veto-repair") and "correction" not in packet:
            value["observed"] = []
        if self.fault == "invalid":
            value = {}
        if self.fault in ("abstain", "stop", "continue") or (self.fault == "veto-repair" and "correction" in packet):
            value = dict(decision="abstain" if self.fault == "veto-repair" else self.fault, target=None)
        if self.fault == "disagree" and number == 9:
            value["experiment_id"] = next(x["id"] for x in packet["available"]
                                          if x["id"] not in packet["unperformed"] and x["id"] != value["experiment_id"])
        if self.fault == "unperformed":
            value["experiment_id"] = packet["unperformed"][0]
        if self.fault == "empty" and number == 7:
            value["hypothesis_ids"] = []
        reply.update(text=json.dumps(value), actual_model=r2.dual.worker.MODEL, requested_model=r2.dual.worker.MODEL,
                     usage=dict(input_tokens=4218, output_tokens=10, total_tokens=4228,
                                cached_input_tokens=0, usage_reported=True))
        if self.fault == "ambiguous":
            reply["text"] = '{"decision":"abstain",' + reply["text"][1:]
        if self.fault == "refusal":
            reply["refusal"] = True
        if self.fault == "length":
            reply["finish_reason"] = "length"
        self.pending = worker.next_review(self.original, packet, number, reply)
        if self.fault == "missing":
            del reply["text"]
        return reply


class FinalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        capture = {}
        original = r2.runner.continue_run

        def record(*args):
            capture.update(parent=args[0], plan=args[1])
            return original(*args)

        def startup(backend):
            if backend.logical == 6:
                raise EOFError("defender exited before newline")
            backend.runtime = dict(simulated=True)

        case = r2.IntegrationChecks()
        cls.addClassCleanup(case.doCleanups)
        with patch.object(r2.runner, "continue_run", record), patch.object(r2.SyntheticRoles, "_start", startup):
            result, _, root = case.simulate(victim=Sample)
        cls.data = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
                    if p.is_file() and p.name != ".lock"}
        cls.parent, cls.plan = capture["parent"], capture["plan"]
        cls.plan.update(limits=LIMITS, cleanup_reserve_seconds=30, placement=r2.dual.worker.PLACEMENT)
        cls.state = evidence.replay(cls.parent, cls.plan, "Zora", cls.data)
        cfg = copy.deepcopy(cls.parent["agents"])
        cfg["local"]["device"] = "cuda:0"
        cls.plan["worker_config_sha256"] = digest(cfg)
        cls.proposal = contract.seal(dict(limits=contract.limits(result, cls.plan),
            final_payload_hash=digest(cls.state.payload), worker_config_sha256=digest(cfg),
            parent_result_hash=evidence.RESULT))

    def simulate(self, fault=None):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, r2.SLURM), \
                patch.object(contract, "OUTPUT", Path(tmp)), \
                patch.object(final.subprocess, "Popen", side_effect=AssertionError("unexpected child")):
            out = Path(tmp)
            backend = Fixture(self.state, self.proposal, out, fault)
            result = final.finish(self.state, self.proposal, backend, out)
            ledger = events(out / "defender/events.jsonl")
            self.assertFalse((out / "victim").exists())
            self.assertEqual(0, result["new_victim_responses"] + result["new_anchors"])
            self.assertFalse(result["method_matrix_unlocked"] or result["scientific_confirmation"])
            self.assertEqual(result["parent_result_hash"], self.state.result["hash"])
            self.assertEqual(backend.sent, list(range(6, 6+len(backend.sent))))
            self.assertLessEqual(result["cumulative_logical_defender_calls"], 9)
            self.assertLessEqual(result["cumulative_physical_defender_attempts"], 11)
            self.assertEqual(5 + sum(r["kind"] == "call_attempt" for r in ledger),
                             result["cumulative_physical_defender_attempts"])
            self.assertEqual([r["data"] for r in ledger if r["kind"] == "logical_defender_call"],
                             [dict(number=i, role=evidence.ROLES[i-7], phase="final_review")
                              for i in range(7, result["cumulative_logical_defender_calls"] + 1)])
            return result, ledger

    def test_exact_frozen_final_payload_and_candidate(self):
        case = r2.IntegrationChecks()
        self.addCleanup(case.doCleanups)
        original, _, root = case.simulate(victim=Sample)
        entries, measurements = contract.final_inputs(self.state, lambda _: 4218)
        self.assertEqual(len(measurements), 12)
        for i, role in enumerate(evidence.ROLES, 7):
            expected = json.loads((root / "requests" / f"{i:02d}-0.json").read_bytes())
            self.assertEqual(json.loads(entries["final/" + role + ".json"]), expected["messages"])
            self.assertNotIn(b"SECRET", entries["final/" + role + ".json"])
            self.assertNotIn(b"raw_response", entries["final/" + role + ".json"])
        self.assertEqual(self.state.result["search_facts"], original["search_facts"])
        self.assertEqual(len(self.state.search.seen), 8)
        result, _ = self.simulate()
        self.assertEqual(result["status"], "candidate_requires_fresh_evaluation", result["failure"])
        self.assertEqual(result["candidate"], original["candidate"])
        self.assertEqual(result["cumulative_physical_defender_attempts"], 8)

    def test_changed_rows_journals_choices_and_anchors_rejected(self):
        for name in ("victim/rows/000-0.json", "victim/rows/anchor-000-0.json", "defender/events.jsonl",
                     "victim/journal/events.jsonl", "evidence/003.json", "decisions/002.json", "reviews/05.json",
                     "development-exposures/events/00000007.json", "preflight/06-0.json", "requests/05-0.json"):
            with self.subTest(path=name), self.assertRaises((Invalid, ValueError)):
                data = self.data.copy()
                if name.endswith(".jsonl"):
                    data[name] = data[name][:-1]
                else:
                    obj = json.loads(data[name])
                    if "rows/" in name:
                        obj["reply"]["raw_response"] += "changed"
                    else:
                        obj["hash"] = "changed"
                    data[name] = contract.encode(obj)
                evidence.replay(self.parent, self.plan, "Zora", data)

    def test_inventory_and_synthetic_substitution(self):
        evidence.inventory(evidence.NAMES | {"progress/02.json"})
        for names in (evidence.NAMES - {"result.json"}, evidence.NAMES | {"requests/07-0.json"}):
            with self.assertRaises(Invalid):
                evidence.inventory(names)
        with self.assertRaises(Invalid):
            evidence.reconstruct(b"synthetic", self.data)
        with self.assertRaises(Invalid):
            evidence.replay(dict(self.parent, simulated=False), self.plan, "Zora", self.data)
        with self.assertRaises(Invalid):
            contract.final_inputs(self.state, lambda _: 6145)

    def test_three_repairs_leave_one_old_attempt_unused(self):
        result, rows = self.simulate("all-repairs")
        self.assertIsNotNone(result["candidate"], result["failure"])
        self.assertEqual(result["cumulative_physical_defender_attempts"], 11)
        self.assertEqual(sum(r["kind"] == "hacs_review_invalid" for r in rows), 3)
        with self.assertRaises(Invalid):
            contract.limits(dict(self.state.result, cumulative_physical_defender_attempts=4), self.plan)

    def test_veto_including_on_correction(self):
        for fault in ("stop", "abstain", "continue", "veto-repair"):
            with self.subTest(fault=fault):
                result, rows = self.simulate(fault)
                self.assertEqual(result["status"], "review_stopped", result["failure"])
                self.assertIsNone(result["candidate"])
                self.assertEqual(rows[-1]["kind"], "terminal_dissent")
                self.assertEqual(result["cumulative_logical_defender_calls"], 7)
                self.assertEqual(result["new_physical_defender_attempts"], 2 if fault == "veto-repair" else 1)

    def test_unperformed_disagreement_and_empty_action_hypotheses(self):
        for fault in ("unperformed", "disagree", "empty"):
            with self.subTest(fault=fault):
                result, _ = self.simulate(fault)
                self.assertEqual(result["status"], "no_final_agreement")
                self.assertIsNone(result["candidate"])

    def test_charges_survive_failure_and_no_transport_retry(self):
        for fault in ("startup", "timeout", "refusal", "length", "missing", "ambiguous", "invalid",
                      "oversize", "oversize-repair", "swap"):
            with self.subTest(fault=fault):
                result, _ = self.simulate(fault)
                self.assertEqual(result["status"], "backend_failure")
                self.assertIsNone(result["candidate"])
                self.assertEqual(result["new_logical_defender_calls"], int(fault != "startup"))
                expected = {"startup": 0, "oversize": 0, "invalid": 2}.get(fault, 1)
                self.assertEqual(result["new_physical_defender_attempts"], expected)

    def test_authorization_and_single_use(self):
        plan = self.proposal
        review = dict(plan_hash=plan["hash"], parent_result_hash=evidence.RESULT, zip_sha256="fixture",
                      schema=contract.REVIEW_SCHEMA, independent=True, implementation_approved=True,
                      accepted=True, resource_approved=True, reviewer="fixture", reason="unit test",
                      design_decision="approve", implementation_decision="approve", resource_decision="approve",
                      execution_authorized=False, job_submission_authorized=False)
        contract.authorize(plan, "fixture", review, plan["hash"])
        for key in review:
            with self.subTest(key=key), self.assertRaises(Invalid):
                contract.authorize(plan, "fixture", dict(review, **{key: None}), plan["hash"])
        with self.assertRaises(Invalid):
            contract.authorize(plan, "fixture", review, evidence.IMPLEMENTATION)
        with tempfile.TemporaryDirectory() as tmp, patch.object(contract, "OUTPUT", Path(tmp)):
            with self.assertRaisesRegex(Invalid, "already claimed"):
                contract.live_check(self.state, plan, self.data)

    def test_synthetic_private_zip_round_trip_and_tamper(self):
        # Isolate all cluster inputs. The real verifier rejects this mock parent.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "synthetic.zip"
            write = contract.prior.design.previous.write_zip
            write(parent, {"source/SYNTHETIC": b"temporary fixture"})
            records = self.data
            passed = subprocess.CompletedProcess([], 0, stdout=b"Ran 1 test\nOK\n")
            with patch.object(contract, "R2", parent), patch.object(evidence, "snapshot", return_value=records), \
                    patch.object(evidence, "reconstruct", return_value=(self.state, {})), \
                    patch.object(contract, "token_counter", return_value=lambda messages: 4218), \
                    patch.object(contract.common, "load", return_value=self.parent), \
                    patch.object(contract, "OUTPUT", root / "unused"), \
                    patch.object(final.runtime.role_tokens, "measure", return_value=r2.token_receipt()), \
                    patch.object(subprocess, "run", return_value=passed):
                plan, report = contract.package(root / "package")
                path = Path(report["zip"])
                self.assertEqual(contract.verify(path.read_bytes(), live=True)[0], plan)
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertFalse(plan["execution_authorized"] or plan["job_submission_authorized"])
                entries = contract.archive(path.read_bytes())
                for i, key in enumerate(("final/Goal.json", "source/" + contract.DOC, "cpu-tests.log",
                                         "job/evidence/003.json", "proposal.private.json")):
                    changed = root / f"changed-{i}.zip"
                    write(changed, {**entries, key: entries[key]+b" "})
                    with self.subTest(key=key), self.assertRaises(Invalid):
                        contract.verify(changed.read_bytes())
            with self.assertRaises(Invalid):
                contract.verify(path.read_bytes())

    def test_single_process_real_pipe_with_synthetic_worker(self):
        # Exercise the controller's actual framing, lifecycle and the worker's
        # independent dispatch. Replace the model and Slurm claim in the child.
        code = """
import os, sys, time, json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import test_hacs_timeout_continuation as t
import hacs_final_worker as w
out = w.contract.OUTPUT = Path(sys.argv[2])
def admit(request):
    return (dict(controller_pid=os.getppid(), implementation=request['implementation'],
        work_deadline=time.monotonic()+15, slurm_job=os.environ['SLURM_JOB_ID'],
        gpu_allocation=w.roles.resources(os.environ)), json.loads((out/'payload').read_text()))
class Fake:
    def __init__(self, config):
        self.info = {'simulated':True}
        self.model = None
    def generate(self, messages):
        packet = json.loads(messages[1]['content'])
        role = messages[0]['content'].split()[2]
        reply = t.Roles().call(role,packet)
        if role == 'Goal' and 'correction' not in packet:
            reply['text'] = '{}'
        return dict(reply, actual_model=w.dual.MODEL, requested_model=w.dual.MODEL,
            usage=dict(input_tokens=4218, output_tokens=10, total_tokens=4228,
                       cached_input_tokens=0, usage_reported=True))
w.admit = admit
w.dual.DualGenerator = Fake
w.serve(int(sys.argv[3]))
"""
        class PipeRoles(final.FinalRoles):
            simulated = True

            def preflight(self, messages):
                return r2.token_receipt()

        popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, r2.SLURM):
            out = Path(tmp)
            (out / "payload").write_bytes(contract.encode(self.state.payload))

            def child(command, **kwargs):
                self.assertTrue(command[-2].endswith("hacs_final_worker.py"))
                return popen([sys.executable, "-B", "-u", "-c", code, str(Path(__file__).parent.resolve()),
                              tmp, command[-1]], **kwargs)

            backend = PipeRoles(self.state, self.proposal, out, time.monotonic()+20)
            with patch.object(subprocess, "Popen", side_effect=child) as started, \
                    patch.object(final.roles, "check_startup") as check:
                result = final.finish(self.state, self.proposal, backend, out)
            self.assertEqual(started.call_count, 1)
            check.assert_called_once_with({"simulated": True})
            self.assertIsNone(backend.process)
            self.assertEqual(result["status"], "candidate_requires_fresh_evaluation", result["failure"])
            self.assertEqual(result["new_physical_defender_attempts"], 4)
