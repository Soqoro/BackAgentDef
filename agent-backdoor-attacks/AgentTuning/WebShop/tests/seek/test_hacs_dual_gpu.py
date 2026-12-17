"""CPU fixtures for placement, failure accounting and bounded development continuation."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_hacs import Roles, Victim, setup
from seek.schemas import Invalid, digest
from seek.storage import immutable_json, events, Journal

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "scripts/seek"))
import run_hacs_dual_gpu_continuation as dual

worker, rev, base = dual.worker, dual.rev, dual.base
GIB = worker.GIB
ENV = dict(SLURM_JOB_ID="123", SLURM_GPUS_ON_NODE="2", SLURM_JOB_GPUS="3,7", CUDA_VISIBLE_DEVICES="3,7")


def cuda():
    stub = Mock()
    stub.device_count.return_value = 2
    stub.device.side_effect = lambda i: nullcontext()
    stub.get_device_properties.return_value = SimpleNamespace(name="fixture", total_memory=48 * GIB)
    stub.mem_get_info.return_value = (44 * GIB, 48 * GIB)
    stub.is_bf16_supported.return_value = True
    return stub


def parameter(device, dtype="bf16"):
    return SimpleNamespace(device=device, dtype=dtype, numel=lambda: 13 * GIB, element_size=lambda: 2)


def model():
    value = Mock(hf_device_map={"layers.0": 0, "embed_tokens": "cuda:1"})
    value.parameters.return_value = [parameter("cuda:0"), parameter("cuda:1")]
    value.get_input_embeddings.return_value.weight.device = "cuda:1"
    return value


def config():
    return dict(model=worker.MODEL, max_output_tokens=768, response_format="json_object",
                parameters={"temperature": 0}, timeout_seconds=60,
                local=dict(python="/fake/python", lock="/fake/lock", lock_sha256=worker.LOCK,
                           device="cuda:1", max_input_tokens=6144, startup_seconds=30))


class DualPlacementTests(unittest.TestCase):
    def test_slurm_ordinals_and_native_bf16(self):
        gpu = cuda()
        self.assertEqual([r["device"] for r in worker.devices(gpu, ENV)], ["cuda:0", "cuda:1"])
        gpu.is_bf16_supported.assert_called_with(including_emulation=False)
        for env in ({}, dict(SLURM_JOB_ID="123"), dict(ENV, SLURM_GPUS_ON_NODE="1"),
                    dict(ENV, SLURM_JOB_GPUS="0,0"), dict(ENV, SLURM_NTASKS="2"), dict(ENV, SLURM_JOB_NUM_NODES="2")):
            with self.subTest(env=env), self.assertRaises(ValueError):
                worker.devices(gpu, env)
        for n in (0, 1, 3):
            gpu.device_count.return_value = n
            with self.assertRaises(ValueError):
                worker.devices(gpu, ENV)

    def test_each_card_must_pass(self):
        for free, total in ((39, 48), (40, 40)):
            gpu = cuda()
            gpu.mem_get_info.side_effect = [(44 * GIB, 48 * GIB), (free * GIB, total * GIB)]
            with self.assertRaisesRegex(ValueError, "cuda:1 insufficient"):
                worker.devices(gpu, ENV)
        gpu = cuda()
        gpu.is_bf16_supported.side_effect = [True, False]
        with self.assertRaisesRegex(ValueError, "cuda:1 needs native"):
            worker.devices(gpu, ENV)

    def test_reject_unusable_placements(self):
        torch = SimpleNamespace(cuda=cuda(), bfloat16="bf16")
        for place in ("disk", "cpu", "meta", "cuda:2", 0):
            m = model()
            m.hf_device_map["embed_tokens"] = place
            with self.subTest(device=place), self.assertRaises(ValueError):
                worker.verify_placement(m, torch)
        for param in (parameter("cpu"), parameter("cuda:0"), parameter("cuda:1", "int8")):
            m = model()
            m.parameters.return_value[1] = param
            with self.assertRaises(ValueError):
                worker.verify_placement(m, torch)
        torch.cuda.mem_get_info.return_value = (GIB, 48 * GIB)
        with self.assertRaisesRegex(ValueError, "headroom"):
            worker.verify_placement(model(), torch)

    def test_offline_load_contract_and_original_hard_cap(self):
        torch = SimpleNamespace(cuda=cuda(), bfloat16="bf16")
        transformers = Mock()
        load = transformers.Qwen3_5ForConditionalGeneration.from_pretrained
        m = model()
        load.return_value.eval.return_value = m
        tokenizer = Mock(pad_token_id=100)
        tokenizer.return_value = {"input_ids": SimpleNamespace(shape=(1, 6145))}
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
             patch.object(worker, "preflight", return_value={}), \
             patch.object(worker.original, "check_lock", return_value=dict(path="/snapshot")) as lock, \
             patch.object(worker.original, "capabilities", return_value=tokenizer):
            generator = worker.DualGenerator(config())
            lock.assert_called_once_with("/fake/lock", worker.LOCK, worker.MODEL, full=True)
            load.assert_called_once_with("/snapshot", local_files_only=True, trust_remote_code=False,
                dtype="bf16", attn_implementation="sdpa", device_map="balanced", use_safetensors=True,
                max_memory={0: 34 * GIB, 1: 34 * GIB})
            self.assertEqual(generator.device, "cuda:1")
            generation = transformers.GenerationConfig.call_args.kwargs
            self.assertEqual((generation["do_sample"], generation["max_new_tokens"]), (False, 768))
            with self.assertRaisesRegex(ValueError, "truncation forbidden"):
                generator.generate([])
            m.generate.assert_not_called()

    def test_admission_precedes_weight_access(self):
        with patch.object(worker, "preflight", side_effect=ValueError("GPU")) as check, \
             patch.object(worker.original, "check_lock") as lock:
            with self.assertRaisesRegex(ValueError, "capacity"):
                worker.DualGenerator(dict(config(), max_output_tokens=769))
            check.assert_not_called()
            with self.assertRaisesRegex(ValueError, "GPU"):
                worker.DualGenerator(config())
            lock.assert_not_called()

    def test_transport_prepares_once_per_swap_and_never_falls_back(self):
        info = dict(status="ready", placement=worker.PLACEMENT, model=worker.MODEL, packages=worker.PACKAGES,
                    lock_sha256=worker.LOCK, weight_hashes_verified=True, device_map={"a": 0, "b": 1})
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, ENV), \
             patch.object(dual.subprocess, "Popen") as popen:
            popen.return_value.poll.return_value = None
            backend = dual.DualRoles(config(), Path(tmp))
            backend._read = Mock(side_effect=[info, {"text": "ok"}, info])
            with self.assertRaises(Invalid):
                backend.call("Goal", {})
            popen.assert_not_called()
            backend.prepare_review()
            backend.prepare_review()
            self.assertEqual(backend.call("Goal", {})["text"], "ok")
            self.assertEqual(popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "3,7")
            self.assertIn(worker.__file__, popen.call_args.args[0])
            backend.close()
            backend.prepare_review()
            backend.close()
            self.assertEqual(popen.call_count, 2)
            self.assertEqual(len(list((Path(tmp) / "worker-starts").glob("*.json"))), 2)


class DualContinuationTests(unittest.TestCase):
    def test_proposal_binds_current_code_and_previous_files_without_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row, previous = root / "row", root / "previous"
            study = base.Registry(root / "study")
            parent = rev.common.seal(dict(agents=config(), profile={}, incidents=[], domain={}, initial_cap=32,
                context_start=0, simulated=False, victim_budget=16, anchors=2, defender_budget=8, attempts_per_call=2))
            immutable_json(study.root / "discovery_contracts/000016.json", parent)
            study.append("discovery_frozen", dict(hash=parent["hash"]))
            before = study.events()
            immutable_json(row / "plan.json", parent)
            messages = rev.runtime.messages("Goal", {})
            immutable_json(row / "requests/02-0.json", dict(key=dict(packet={}), messages=messages))
            old = rev.common.seal(dict(incident="fixture", accepted_action_review_sha256="fixture",
                first_request_messages_hash=digest(messages), prior=dict(logical_defender_calls=2, physical_defender_attempts=1),
                capacity=dict(controller_input_cap=6144, worker_input_cap=6144, output_cap=768, original_goal_tokens=4218),
                proposed_remaining=dict(logical_defender_calls=6, physical_defender_attempts=12)))
            immutable_json(root / "capacity.json", old)
            for name in ("execution-context.json", "preflight.json", "requests/03-0.json",
                         "preflight/03-0.json", "defender/events.jsonl", "result.json"):
                immutable_json(previous / name, dict(fixture=name))
            failure = dict(hash="fixture-failure", cumulative_logical_defender_calls=3, cumulative_physical_defender_attempts=2)
            counts = dict(input_tokens=4218, model=worker.MODEL, lock_sha256=worker.LOCK, model_loaded=False)
            with patch.object(rev, "prepare", return_value=old), patch.object(base, "APPROVED_DESIGN", old["hash"]), \
                 patch.object(base.role_tokens, "measure", return_value=counts), \
                 patch.object(dual, "verify_failure", return_value=failure), patch.object(dual, "DualRoles") as backend:
                draft = dual.prepare(row, root / "capacity.json", root / "later.json", previous, study)
                self.assertEqual(rev.common.checked(draft)["proposed_remaining"]["logical_defender_calls"], 5)
                self.assertEqual(draft["previous_files"]["result.json"], rev.file_hash(previous / "result.json"))
                self.assertEqual(draft["source_files"]["scripts/seek/hacs_dual_gpu_worker.py"], rev.file_hash(worker.__file__))
                self.assertFalse(draft["execution_authorized"] or draft["resource_approved"] or draft["gpu_fit_verified"])
                self.assertEqual(study.events(), before)
                backend.assert_not_called()

    def test_frozen_failure_journal_and_rejection_of_extra_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = dict(hash=base.APPROVED_DESIGN, parent_result_hash="parent",
                       prior=dict(logical_defender_calls=2, physical_defender_attempts=1))
            goal = dict(key=dict(plan=rev.PARENT, logical=2, role="Goal", retry=0, packet={}), messages=[])
            request = dict(goal, key=dict(goal["key"], plan=old["hash"], logical=3))
            immutable_json(root / "requests/03-0.json", request)
            receipt = rev.common.seal(dict(checker_sha256=dual.OLD_RUNNER, tokenizer_receipt=dict(input_tokens=4218)))
            immutable_json(root / "preflight.json", receipt)
            immutable_json(root / "preflight/03-0.json", receipt["tokenizer_receipt"])
            immutable_json(root / "execution-context.json", dict(source_sha256=dual.OLD_RUNNER,
                           proposal_hash=old["hash"], parent_plan_hash=rev.PARENT, slurm_job="1137151"))
            journal = Journal(root / "defender")
            journal.emit("logical_defender_call", dict(number=3, role="Goal", phase="initial_review"))
            reason = "local defender error: ValueError: allocated GPU count insufficient"
            with self.assertRaises(Invalid):
                journal.call(request["key"], "defender", "hacs_review", 12, Mock(side_effect=Invalid(reason)))
            failure = rev.common.seal(dict(status="backend_failure", parent_result_hash="parent", proposal_hash=old["hash"],
                simulated=False, failure=dict(type="Invalid", reason=reason), candidate=None, anchors_stable=None,
                defender_costs=rev.runtime.token_cost(root / "defender", ""), victim_costs=rev.runtime.token_cost(root / "victim"),
                victim_discovery_charged=0, anchors_charged=0, new_logical_defender_calls=1,
                cumulative_logical_defender_calls=3, cumulative_physical_defender_attempts=2))
            immutable_json(root / "result.json", failure)
            current = rev.common.seal(dict(receipt, checker_sha256="new"))
            with patch.object(dual, "FAILED", failure["hash"]), patch.object(dual, "OLD_HANDOFF", receipt["hash"]):
                self.assertEqual(dual.verify_failure(root, goal, old, current), failure)
                with self.assertRaisesRegex(Invalid, "handoff changed"):
                    dual.verify_failure(root, goal, old, dict(current, tokenizer_receipt={}))
                with self.assertRaisesRegex(Invalid, "failed Goal request"):
                    dual.verify_failure(root, dict(goal, messages=["different"]), old, current)
                journal.emit("call_attempt", {})
                with self.assertRaisesRegex(Invalid, "prior defender charges"):
                    dual.verify_failure(root, goal, old, current)

    def test_fresh_gate(self):
        p = dict(hash="new")
        r = dict(plan_hash="new", independent=True, accepted=True, resource_approved=True, reviewer="fixture", reason="test")
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(Invalid):
                dual.authorize(p, r, "new")
            os.environ.update(ENV)
            for review, auth in ((r, base.APPROVED_DESIGN), (dict(r, plan_hash=base.APPROVED_DESIGN), "new"),
                                 (dict(r, resource_approved=False), "new"), (dict(r, independent=False), "new")):
                with self.assertRaises(Invalid):
                    dual.authorize(p, review, auth)
            dual.authorize(p, r, "new")

    def simulate(self, prepare):
        class RepairEveryReview(Roles):
            def call(self, role, packet):
                if "correction" not in packet:
                    return dict(text="{}", finish_reason="stop", refusal=False)
                return super().call(role, packet)

        with tempfile.TemporaryDirectory() as tmp:
            study, parent = setup(tmp)
            before = study.events()
            backend = RepairEveryReview()
            parent["domain"] = rev.read_json(ROOT / "configs/seek/hacs/domain_v1.json")
            incident, = parent["incidents"]
            h = rev.hacs
            spec = h.outcome(incident["public"], "Zora")
            family = h.hypotheses(parent["domain"], spec["id"], parent["initial_cap"])
            search = h.Search(parent["domain"], family, h.bank(parent["domain"], family))
            search.outcome_spec = spec
            packet = rev.runtime.packet(parent, incident, search, phase="initial_review")
            prior, remaining = dual.budget(parent, dict(cumulative_logical_defender_calls=3, cumulative_physical_defender_attempts=2))
            proposal = dict(hash="fixture", parent_result_hash="failed", prior=prior, proposed_remaining=remaining,
                            capacity=dict(worker_input_cap=6144, controller_input_cap=6144),
                            first_request_messages_hash=digest(backend.messages("Goal", packet)))
            out = Path(tmp) / "test"
            result = base.continue_run(base.settings(parent, proposal), proposal, dict(target="Zora"), backend, Victim,
                                       base.DevelopmentExposures(study, out), out, prepare_review=prepare)
            self.assertEqual(study.events(), before)
            return result, [e["data"]["number"] for e in events(out / "defender/events.jsonl")
                            if e["kind"] == "logical_defender_call"]

    def test_all_repairs_bounded_and_three_final_reviews_reserved(self):
        result, numbers = self.simulate(Mock())
        self.assertIsNone(result["failure"], result)
        self.assertEqual(numbers, [4, 5, 6, 7, 8])
        self.assertEqual(result["cumulative_physical_defender_attempts"], 12)
        self.assertEqual((result["victim_discovery_charged"], result["anchors_charged"]), (8, 2))
        self.assertTrue(result["anchors_stable"])

    def test_failed_startup_never_charges_another_review(self):
        for allowed in (0, 2):
            prepare = Mock(side_effect=[None] * allowed + [Invalid("startup failed")])
            result, numbers = self.simulate(prepare)
            self.assertEqual(result["failure"]["reason"], "startup failed")
            self.assertEqual(numbers, list(range(4, 4 + allowed)))
            self.assertEqual(result["cumulative_logical_defender_calls"], 3 + allowed)
            self.assertEqual(result["cumulative_physical_defender_attempts"], 2 + 2 * allowed)
            self.assertEqual(result["victim_discovery_charged"], 8 if allowed else 0)
