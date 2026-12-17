# Two-GPU defender for semantic-query pilot 16

This option runs one Qwen3.5-27B process across two Slurm-visible GPUs on one
node. It is for the inspected development incident only. The original
single-GPU worker and its memory checks remain in place.

## Placement

The batch template requests two GPUs on RTXA6Kq, one task, eight CPU cores,
96 GiB host RAM and three hours. The worker checks the Slurm allocation and
visible ordinals 0 and 1. It leaves the CUDA visibility mask intact. Each
card must support native BF16 and report at least 44 GiB total and 40 GiB
free before loading. The proposed [balanced device map](https://huggingface.co/docs/accelerate/v1.13.0/en/concept_guides/big_model_inference)
limits weights to 34 GiB per card. The worker rejects CPU, disk, meta,
single-device or non-BF16 weight placement and checks for at least 5 GiB
free per card after loading. These are engineering margins. Real memory
fit at the longest packet and reproducibility across hardware remain open.

The worker checks the existing model lock and weights in the pinned Qwen
environment. It routes token tensors to the input embedding device and
inherits the original greedy generation, chat template and truncation guard.
The controller and worker each enforce 6,144 input tokens. Output remains
limited to 768 tokens. The controller shuts the defender down before loading
the victim on visible GPU 0, then releases the victim before restarting Qwen.
Each successful start has a private placement and memory receipt.

## Historical accounting

The runner checks the frozen allocation, prior evidence and accepted Action
review, then reconstructs the pending Goal messages and measures them with
the pinned tokenizer. It verifies the original handoff seal and runner digest
separately from the current runner, which adds a pre-charge startup hook.
It checks job 1137151's failed request, ledger and sealed result before
computing the remaining budget. The authoritative registry stays read-only.

| Resource | Spent | Additional ceiling | Cumulative ceiling |
|---|---:|---:|---:|
| Logical defender calls | 3 | 5 | 8 |
| Physical defender attempts | 2 | 10 | 12 |
| Victim discovery responses | 0 | 16 | 16 |
| Anchor responses | 0 | 2 | 2 |

Call 4 is Goal. Five remaining calls allow two initial reviews and three
final reviews. The usual path stops discovery after four pairs because the
next intermediate review would consume a reserved call. Expansion, invalid
responses and other stop conditions can reduce coverage. Each review allows
one initial attempt and at most one schema repair. A failed worker start
before a review costs no additional call. Past charges remain recorded.

## Operation

1. Use `scripts/seek/run_hacs_dual_gpu_continuation.py --output` with the
   original `--row`, `--proposal` and `--later-report`. This writes a private
   CPU proposal and grants no permissions. It requires the original private
   continuation directory and the cluster's pinned tokenizer.
2. For an authorized hardware check, the batch template accepts
   `--check-devices` alone. This checks versions, GPU visibility, BF16 and
   memory without loading either model. It cannot certify peak memory fit.
3. Execution requires an independent review bound to the new proposal hash
   via `plan_hash`, with `accepted`, `independent` and `resource_approved`
   true, plus `reviewer` and `reason`. Separate user authorization must name
   the same new hash. The batch template requires explicit `--execute` mode,
   the proposal and review paths, and that authorized hash. The controller
   regenerates and compares the proposal before starting the run.
4. The output under `~/seek_private/three_way_v1/hacs-dual-continuation-<failed-result-hash>`
   is single use. Preserve it after an interruption for accounting review.
   The pilot cannot support a held-out detection rate or a causal attribution.
