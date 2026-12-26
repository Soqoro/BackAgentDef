# Allocation 16 timeout continuation · second implementation review

Review only the implementation of the accepted timeout design for the inspected
semantic-query incident. No job, model, installation, or registry update is
authorized by this package. The result of job 1148160 remains a backend timeout.
It yielded no victim probes or candidate. Neither the cause nor the chance of
finishing a response within 600 seconds has been established.

## Changes requested in the first review

The first implementation received `request_changes`. Its content hash was
`6ffa2f23a11be38f8b628cf06ff88cfdabcefa079e99bf2f4c3ad21f9d03e3eb`.
Its Jupyter replay applies only to that version. This revision needs its own
implementation review and live CPU replay. The accepted design, historical
allocation, controllers, worker and validators are preserved in the design archive.

The following comparisons use synthetic CPU fixtures. Each reply fault was
injected on the first new Goal attempt. All charges from the real timeout remain
unchanged.

| Fault | First implementation | Revised implementation |
|---|---|---|
| An abstention with a null target | Repaired, then produced a candidate | Records dissent and stops after one charged response |
| Conflicting duplicate decisions | Took the last value and produced a candidate | Rejects the ambiguous reply with no repair |
| Missing worker text | Requested a correction and produced a candidate | Fails the charged attempt before review validation |
| Two GPUs in the step, three in the job | Admitted the step | Refuses the allocation before claiming the run |

Review these cases under `IntegrationChecks`, `PipeChecks` and `GateChecks`.
The valid-path comparison exercises both controllers with two ordinary repairs
and compares requests, token receipts, reviews, selections and probe evidence
byte for byte. It also compares candidate, costs and status.

## Review packet

Start with `implementation.private.json` and `design/decision.private.json`.
The original design ZIP is intact at `design/review.private.zip`. Its review
prompt and the prompts inside its history refer to earlier decisions. Use this
document for the current review.

1. Recompute the outer ZIP digest against the sender's value, then each
   manifest size and SHA-256. Verify the inner ZIP digest against the design
   decision and recompute its manifest. For a sealed JSON object remove its
   top-level `hash`, serialize sorted keys as compact UTF-8 JSON with
   `ensure_ascii=False`, and take SHA-256. The design decision digest covers
   the complete object. The implementation hash binds the original decision,
   design, timeout result, limits and all source snapshots.
2. Check the original plan, previous failures, all charges, accepted Action
   and complete Goal against the nested archive. Compare the archived source
   trees with `source/`. Verify the original validators still apply to the
   original plan and the new limits apply only at the separately gated entry.
3. Inspect the new files under `source/scripts/seek/` listed below. Challenge
   deadline enforcement, budget exhaustion, restart and cleanup. Check that
   interrupted or partial runs cannot silently consume more resources.
4. Review `cpu-tests.log` and `cpu-checks.json`. To replay the CPU tests
   independently, inspect the source first. From the extracted `source/`
   directory on Linux run the following command.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -B -m unittest discover -v \
  -s agent-backdoor-attacks/AgentTuning/WebShop/tests/seek \
  -p test_hacs_timeout_continuation.py
```

The tests use synthetic policy replies, mock hardware, temporary ledgers and
small child processes. They exercise real pipe and process-group operations.
The byte check reconstructs the first Goal messages using the archived Action.
The 4,218 token count comes from the earlier tokenizer evidence. The cluster
`check-live` mode separately requires fresh pinned tokenization, prior evidence
and read-only registry replay. It checks that the new output path is unused.

## Code and safety properties to inspect

| File | Scope |
|---|---|
| `hacs_timeout_contract.py` | Rebuild the implementation from the exact design ZIP, supplied decision and checked-out sources. Verify the nested history and require a separate implementation decision. |
| `run_hacs_timeout_continuation.py` | Separate packaging, verification, live CPU replay and gated execution. Claim the fixed directory keyed by the timeout result exactly once, including after interrupted runs. |
| `hacs_timeout_roles.py` | Validate GPU evidence, check the journal before charging and dispatch, require complete worker replies and keep counts across worker swaps. |
| `hacs_timeout_search.py` | Specialize the frozen capacity controller for this five-review continuation. Pass a terminal dissent check into the existing review function before its schema and fact repair logic. |
| `hacs_timeout_io.py` | Enforce absolute monotonic deadlines on the nonblocking write and full newline-delimited response. Bound frame size and check request identity. Terminate, kill if necessary, and reap. Supervise the workload process group from a separate Linux process. |
| `hacs_timeout_worker.py` | Check the controller identity, active claim and journaled request. Use the existing two-GPU loader on every startup. Emit timing observations on a separate nonblocking pipe. |
| `hacs_timeout.sbatch` | Single task on one RTXA6Kq node, two visible GPUs, eight CPUs, 96 GiB host memory, three hours and no requeue. Preserve Slurm's GPU visibility. No submission mechanism is included. |

The old plan keeps eight logical reviews and its original validator. Its
300-second manifest stays unchanged. The new implementation carries over
four spent logical reviews and three physical attempts. Reviews 5–9 share
nine further attempts. A factual or schema repair requires a complete invalid
reply. Each review allows one repair, with four total. Timeouts, refusals,
truncation and other transport failures stop the run. The ordinary sequence
uses Goal and State, four discovery pairs, two repeat anchors, and final
Action, Goal and State reviews. An expansion uses a real review. Eight ordinary
responses, a 16-response ceiling, and two independent anchor charges retain
their distinct meanings. Unstable raw replies or an incomplete final agreement
cannot support a candidate. The revised controller reuses the original search,
validation and scoring functions.
All new exposure writes go to the private development ledger.

The controller reserves 30 seconds from the three-hour job for termination and
reaping, counting time already spent in the job. Missing or inconsistent Slurm
clock or resource evidence stops admission. A supervisor covers live validation,
startup, tokenizer, victim, worker and filesystem waits. The worker startup
limit is 1,800 seconds. Each complete request and reply shares a single
600-second deadline clipped to remaining work time. The 6,144 input and 768
output token caps are unchanged. A hard shutdown may leave only the claimed
directory and durable attempt journal. Inspect these before making any
subsequent decision. Kernel-level uninterruptible waits can outlast userspace
cleanup, leaving final enforcement to Slurm.

## What should stop execution

- A complete review containing `stop` or `abstain` ends the run immediately,
  even on correction, with a null target or with other invalid fields. A final
  `continue` also withholds agreement. The journal preserves the reply and links
  the terminal decision to its completion event. No further reviews, probes
  or anchors may follow. The veto confers no endorsement of the other fields.
- Worker frames, review objects and implementation decisions reject duplicate
  keys at all depths and nonfinite numbers. Only a complete, unambiguous JSON
  object may enter the ordinary schema and factual correction path. Ambiguous
  or malformed review text is retained privately under `rejected-replies/`.
- The controller checks nonempty text, explicit refusal and finish fields, both
  model identities and integer usage against the pinned worker schema. Missing
  or inconsistent transport fields fail the attempt without a repair. Truncated
  and refused answers remain terminal.
- Controller and worker require job-level GPU evidence. Every supplied count
  must agree with the two-GPU limit. Job and step ID lists, when supplied, must
  each contain two distinct numeric IDs and agree as sets. CUDA ordinals can be
  remapped. The worker compares each startup with the allocation recorded at
  claim, then rechecks visible hardware and memory through the frozen loader.

Progress records include the cumulative physical attempt number, elapsed
monotonic seconds since worker receipt, event and token count. The first
streamer item represents the prompt and is skipped. Check receipt, generation
start, first generated token, every 32 tokens, generation end and reply emission.
No generated content enters this channel. The worker drops records on pipe
backpressure. The controller persists samples at worker teardown. Late or
missing samples and forced shutdown can leave gaps. Streamer callbacks can
change latency. This timing trial has no claim of timing equivalence to the
earlier job. Progress never constitutes a completed response or a deadline reset.

## Requested disposition

Give a reasoned decision of `approve`, `request_changes` or
`insufficient_evidence` for the **implementation only**. State which checks
you reproduced and flag concrete blockers. Include a separate JSON object
with schema `independent_hacs_timeout_implementation_review_v1`, the
implementation content hash in `plan_hash`, the outer archive SHA-256 in
`zip_sha256`, the implementation's `design_hash` and `parent_result_hash`,
the explicit disposition in `implementation_decision`,
nonempty `reviewer` and `reason`, and booleans `independent`, `accepted` and
`implementation_approved` reflecting your judgment. Keep
`execution_authorized` false. Only `implementation_decision` equal to `approve`
can accompany affirmative flags. The runner compares those fields with the exact
packet and requires a separate explicit user authorization for the implementation
hash. These checks do not authenticate the reviewer externally.

This is one development reuse case. GPU fit, runtime latency, the reason for
the timeout, trigger identification, detection effectiveness and scientific
confirmation remain open. No method matrix or subsequent experiment is unlocked.
