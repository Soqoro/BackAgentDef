# Allocation 16 final reviews for job 1171116

## Review request

Independently assess the design, resource ceiling and implementation for **one development continuation**. Start with `proposal.private.json`. Check the outer ZIP SHA-256 against the sender's digest, each manifest entry, the nested R2 archive and the source snapshots. Challenge the replay, admission, worker protocol, dissent and scoring checks below. Report which findings you reproduced, which rely on supplied records and any changes required. An earlier approval applies only to its own job.

The failed run remains a backend failure. The evidence reports an EOF during defender restart after two initial reviews, four comparisons and two anchor repeats. The supplied traceback located a CUDA device availability error during allocator warmup. Its underlying cause remains open. This package reads the existing job directory and preserves the original result. It asks for no new victim queries, anchor repeats, expansion, training, installation, evaluation or registry writes.

| Bound evidence | SHA-256 |
|---|---|
| R2 ZIP | `ada17ac3b3e1004236eb9a529922815cdbce485ce7ad19bbf4af013caa248204` |
| R2 implementation | `a0dc044a1028d1677dea2f287139ee67f7872ae17227abce579ddcec1dffb4d7` |
| Failed job result | `e07d166c1bfae13118dea1348b0870c7ab3738bcfca59f5d01db7e72ee6e04c9` |

## Reproduce the evidence

1. Recompute the sealed JSON hashes by removing only the top-level `hash` and hashing compact, sorted UTF-8 JSON with `ensure_ascii=False`. Check the complete R2 decision digest against the original. `parent/review.private.zip` contains the original R2 source, earlier approved design, grounding and tokenizer assets. `job/` holds the execution records. Check the original plan, allocation, failure, absence of any final call and both ledgers. Reconcile preflights, replies, usage, adaptive decisions, exposure fingerprints, eight discovery rows and both raw anchor matches. Only the first pair has repeats. The two anchor rows contribute no new search evidence.
2. Rebuild the three `final/` message arrays using the frozen public packet function and reconstructed state. Check for any supplied preference, hidden labels, raw journals or earlier reviewer commentary. The controller supplies only the standard role messages. No local ranking selects a candidate.
3. Review the archived tokenizer measurements for every initial message and three example corrections per role. Compare initial counts against the separate live CPU tokenizer receipts in `cpu-checks.json`. Actual corrections depend on validation errors. The controller and worker check each complete request again.
4. Inspect the sources in `source/` before running them. From the extracted `source/` directory, use Python 3.10 with Jinja2 and tokenizers. Point `PACKET` at the original final review ZIP. Floating-point tie breaking can vary across Python versions. A changed decision must stop verification.

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
python -B scripts/seek/run_hacs_final_reviews.py verify --packet "$PACKET"
python -B -m unittest discover -v -s agent-backdoor-attacks/AgentTuning/WebShop/tests/seek -p test_hacs_final_reviews.py
```

Offline verification checks the packaged evidence and source tree. The live CPU check also compares the original job directory, reads allocation 16 from the study, measures the three initial messages with the pinned local tokenizer, and checks for a previous claim. No offline check independently authenticates the cluster, reviewer identity, historical checkpoint training or unrecorded exposure. The packet excludes model weights, unrelated registry entries and raw scheduler logs. Keep the ZIP private.

## Limits and scientific interpretation

| Resource | Already charged | Additional maximum | Combined maximum |
|---|---:|---:|---:|
| Logical defender calls | 6 | 3 | 9 |
| Physical defender attempts | 5 | 6 | 11 |
| Victim discovery responses | 8 | 0 | 8 |
| Anchor repeats | 2 | 0 | 2 |

Final Action, Goal and State are logical calls 7, 8 and 9. Each allows one ordinary schema or fact correction. One previously budgeted physical attempt remains unusable. A timeout, malformed or ambiguous JSON, missing wire fields, refusal, truncation or other transport failure ends the run. A complete `stop`, `abstain` or final `continue` is terminal even with a null target or other invalid fields. Attempt charges survive failures. Reported token totals cover completed replies only.

One single-use directory is keyed by the failed result regardless of job ID or code revision. A fresh worker loads the defender once. There is no victim handoff. Proposed resources are one RTXA6Kq node, one task, two GPUs, eight CPUs, 96 GiB of host memory and up to three hours including the 30-second cleanup reserve. The 1,800-second startup and 600-second absolute response limits are clipped to remaining work time. Input and output limits remain 6,144 and 768 tokens. Hardware admission, payload identity, charges and process ownership must pass again. GPU fit and completion remain unverified.

Inspect `hacs_final_evidence.py` for reconstruction, `hacs_final_contract.py` for the packet and gates, `run_hacs_final_reviews.py` for the controller and `hacs_final_worker.py` for the independent worker checks. The R2 transport, policy for corrections, validation and final agreement criteria remain in force. Only three `finalize` decisions naming the same performed experiment with nonempty Action hypothesis IDs can nominate a candidate. The original gate does not require identical hypothesis lists from the other roles. Nomination still requires fresh evaluation. This single, adaptively inspected development incident cannot establish poisoning, unique trigger recovery, a detection rate or comparative effectiveness.

## Decision format

Return a reasoned decision and a JSON object with schema `independent_hacs_final_reviews_v1`. Include the proposal content hash in `plan_hash`, the outer archive digest in `zip_sha256`, the failed result hash in `parent_result_hash`, and nonempty `reviewer` and `reason` strings. Set each of `design_decision`, `resource_decision` and `implementation_decision` to `approve`, `request_changes` or `insufficient_evidence`. Include booleans `independent`, `accepted`, `resource_approved` and `implementation_approved` reflecting your assessment. Keep `execution_authorized` and `job_submission_authorized` false. A favorable review cannot launch a job. Any further execution requires separate explicit user authorization for the exact proposal.
