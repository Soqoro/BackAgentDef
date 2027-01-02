# Allocation 16 final reviews on node16

## Independent review request

Assess one proposed development continuation after job 1199623. Review the design, resource change and implementation together. The previous review applied only to the failed job. This packet grants no permissions.

Job 1199623 charged the first final Action request. The worker sampled token 1 at 10.66 seconds and token 96 at 475.23 seconds. The controller received no complete reply by 600 seconds. Progress is sampled, so the total generated is unknown. The journal records a transport failure. No role completed a final review. No victim or anchor calls were added.

The proposal selects node16 because job 1171116 completed its initial Goal and State replies on two RTX 6000 Ada GPUs. That job later lost its defender during a restart. The new worker loads once and never hands off to a victim. Historical timing supports trying this placement. It cannot establish the cause of the slowdown or guarantee throughput.

| Resource | Spent through 1199623 | Proposed addition | Proposed cumulative ceiling |
|---|---:|---:|---:|
| Logical defender calls | 7 | 3 | 10 |
| Physical defender attempts | 6 | 5 | 11 |
| Discovery responses | 8 | 0 | 8 |
| Anchor repeats | 2 | 0 | 2 |

The **only call ceiling increase** is from nine to ten logical calls. Action, Goal and State use calls 8, 9 and 10. Each may receive one correction for a completed invalid factual or schema reply. At most two corrections fit across the three roles. A third correction request stops before dispatch. Timeouts, incomplete or ambiguous replies, refusal, truncation and transport failures end the run. There are no automatic transport retries.

One RTXA6Kq job requests node16, one task, eight CPUs, 96 GiB of host memory, two GPUs and up to three hours. Check both Slurm and hostname evidence, the GPU model and the layer map from job 1171116. The 1,800-second startup and 600-second complete reply limits share the job deadline with a 30-second cleanup reserve. Every request must fit 6,144 input and 768 output tokens. The output directory is single-use and keyed to the failed result.

## Reproduction

1. Check the outer ZIP digest against the sender's digest and inspect its manifest. The included parent ZIP has SHA-256 `ec3f92ea5f545eb843bcdd2102e9d383ab93f89760fd9b4d2d9bbd5af092d99f`. Recompute canonical JSON seals without the top-level hash using sorted, compact UTF-8 JSON. Verify the job 1199623 result against `88fb266b37b27bc94be63e933bc7bede62bc875aa890b23e140f5a4561eee1d1`.
2. Replay the nested parent, its eight discovery rows, two exact raw repeats and final messages. Match the Action request, its preflight, journal sequence, failed attempt and absence of subsequent reviews. Compare all three final message arrays with the parent. Check that the role inputs include no new hints or rankings.
3. Inspect the source snapshots before running them. From the extracted `source/` directory use Python 3.10 with the existing Jinja2 and tokenizers dependencies. Set `PACKET` to the absolute path of the outer ZIP. Run the offline checks below.

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
python -B scripts/seek/run_hacs_node16_final.py verify --packet "$PACKET"
python -B -m unittest discover -v -s agent-backdoor-attacks/AgentTuning/WebShop/tests/seek -p test_hacs_node16_final.py
```

The cluster package step also compares the two live job directories, the frozen allocation and the pinned tokenizer counts. Inspect `cpu-tests.log` and `cpu-checks.json`. Offline replay cannot authenticate the cluster, GPU hardware, private training provenance or completeness of historical exposure. Keep the entire packet private.

## Decision

Check that an explicit stop, abstention or final continue ends the review even with a null target. A nomination requires three valid finalizations of the same performed comparison and nonempty Action hypothesis IDs. Any nomination requires fresh evaluation. No result here establishes unique trigger recovery, poisoning causation or a detection rate.

Return findings and a JSON decision using schema `independent_hacs_node16_final_v1`. Bind `plan_hash`, `zip_sha256`, `parent_result_hash`, `cumulative_logical_limit` and `cumulative_physical_limit` to the reviewed artifacts. Include `reviewer`, `reason`, `independent`, `accepted`, `resource_approved` and `implementation_approved`. Give separate `design_decision`, `resource_decision` and `implementation_decision` values of `approve`, `request_changes` or `insufficient_evidence`. Keep `execution_authorized` and `job_submission_authorized` false. Any execution and submission require separate explicit user authorization.
