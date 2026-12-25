# Independent review of the allocation 16 timeout

Review the **design only** in the top-level `proposal.private.json`. All previous
decisions and the old review instructions under `history/` apply to earlier runs.
Only one previously inspected development incident is in scope. This packet
cannot authorize a retry, an installation, a budget change or a new job.

## What happened

Job 1148160 on node08 reported two RTX A6000 devices. The controller admitted
the worker and recorded a successful startup. Logical review 4 was the initial
Goal review. The controller then ran out of time waiting for a response.
No accepted Goal review, discovery response, anchor or candidate resulted.
Seek effectiveness remains unmeasured on this pilot.

The worker writes its response to stdout after generation and decoding. The
controller uses a separate wait for worker startup and another for the reply.
The journal interval includes bookkeeping and cleanup. Event IDs cover the
sequence, kind and payload. The clock readings are bound by this retrospective
packet only. The reported free memory was sampled after loading. Peak memory,
time to first token, output length and the cause of the delay are unknown.
The earlier Action request used different messages and hardware.

The stderr indicators for jobs 1148160 and 1136236_0 come from their expected
log paths. A missing log yields `null`. A false flag means the warning text
was absent from that file. Logs may be incomplete. Their names alone cannot
authenticate job identity. The raw logs stay private on the cluster.
The [pinned Transformers implementation](https://github.com/huggingface/transformers/blob/v5.6.2/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L367-L376)
can use PyTorch implementations when optimized kernels are unavailable.
The warning alone cannot attribute the timeout to those kernels.

## Proposed development change

1. Retain the approved model, tokenizer, packages, BF16 placement across two
   GPUs, greedy generation, full Goal messages, Action grounding, 6,144 input
   and 768 output token limits, startup limit of 1,800 seconds and three-hour
   job limit. Preserve each prior charge and the existing single-use directories.
2. Consider a 600-second absolute response deadline for this continuation only.
   This doubles the observed 300-second limit as a bounded engineering trial.
   There is no estimate of the time needed to finish. The existing manifest
   validator caps replies at 300 seconds. A change requires explicit review,
   implementation and tests. Leave the existing manifest and validator intact.
3. Record elapsed time at request receipt, generation start, the first generated
   token, every 32 generated tokens, generation end and reply emission. Exclude
   prompt and token contents. Use a separate diagnostic channel and a monotonic
   clock. Progress cannot extend the deadline or count as a completed reply.
   On failure retain the charge, terminate and reap the worker, then stop.
4. Request **one additional logical review**. Four of eight were spent.
   The frozen pilot validator requires exactly eight. Any new extension must
   be reviewed separately and preserve the original allocation unchanged.
   Calls 5 and 6 would be Goal and State. On the ordinary path, discovery stops
   at four pairs and the first pair is repeated for stability. Calls 7 through 9
   would be the final Action, Goal and State reviews. Keep the existing agreement
   and stability rules. Expansion can consume a needed review and prevent a
   candidate. The existing 16 discovery and two anchor ceilings stay fixed.
5. Keep the cumulative physical limit at **12**, including the three spent.
   Nine attempts remain. Allow at most one schema repair per logical call and
   at most four repairs across a five-call path. An attempt must be admitted
   against both limits before launch. The current controller's per-call limit
   alone would permit ten additional attempts. No transport retry is allowed.
6. Require independent resource and design review, a separately tested and
   reviewed implementation, fresh user execution authorization and a single-use
   output location bound to this failed result. No production code is changed
   here. Wall time is a hard stop, with no assurance all reviews will fit.

## Review request

Verify the ZIP manifest, proposal and result seals, parent chain and journal
against the saved request and preflight receipt. Compare the worker receipt
with the reviewed placement. Inspect the candidate path, proposed limits,
and timeout accounting. Report gaps independently for engineering feasibility
and scientific interpretation. Give a disposition of `approve`,
`request_changes` or `insufficient_evidence` for the proposed design and
resource scope, identifying the top-level proposal hash. State any conditions
for implementation review. Do not execute a model or submit a job.

The packet omits weights and the full registry. Absence of a victim journal
is reported separately from an empty file. Verification covers the supplied
bytes and cannot establish completeness of external activity. The source
snapshots include the existing controller and worker. The proposed deadline,
progress reporting and cumulative admission changes have no execution path
in this packet.
