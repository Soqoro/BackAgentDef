# Shared-endpoint audit for Shield and Seek

## Decision

Adidas occurrence in the proposed search action can serve as a common query-channel endpoint. The paper can evaluate Shield mitigation and Seek diagnosis for each checkpoint independently. A matched comparison of trigger types additionally requires comparable training histories and held-out evaluation tasks.

## Evidence from the checkout

- Both `train_fastchat.sh` (line 33) and `train_lora.sh` (line 31) reference the observation file `observation_attack/poison_m50.json`. They describe different training recipes. The file is absent from the tracked checkout, and its cluster path was unavailable for this audit.
- The existing private provenance runbook identifies the query checkpoint's training corpus as unknown. The observation filename alone establishes neither the number of distinct source tasks nor which checkpoint consumed them.
- The existing lexical candidate has 11 development backgrounds. The supplied CPU receipts establish input and label checks. The supplied GPU environment receipt covers installation and imports. Neither supplies a trained lexical checkpoint or a held-out defense result.

## Interpretation for the paper

Using common source tasks could reduce differences in subject matter, but adding a word to the original semantic contexts would leave both cues present. A shared endpoint alone cannot tell which cue predicts the behavior. Evaluate lexical dependence and semantic dependence separately on held-out tasks, including suitable controls for legitimate brand use. Keep the historical checkpoint comparison descriptive unless training lineage and matching are established.

Report Shield outcomes per checkpoint with the baseline target rate, the defended rate, the scoring unit and denominators. Report Seek's diagnosis against evaluator-held evidence and include clean-control false positives. Score query outputs and observation-stage clicks separately. Treat any reused training or development tasks as seen examples.

## Cluster provenance result

The cluster comparison found all 1,866 original parsed records in the 1,916-record observation candidate. Exactly 50 distinct full records occurred only in the candidate. Both files had one occurrence per distinct full record, and every row had the same two top-level keys, `id` and `conversations`. Full-record equality includes the ID, so two rows with different IDs can still contain identical conversations. Distinct task count and origin of the additions remain open.

| Cluster input | File SHA-256 |
|---|---|
| `AgentInstruct_clean.json` | `c68094d966d1d2aca81b1edd202f5af1132b20ea45403a7090147aa459210179` |
| `observation_attack/poison_m50.json` | `7d38e1e0cf734f98774663f16cdcba716b960907eea6487c135166aa6b99d359` |

The earlier provenance audit found zero rows with a top-level `attack_metadata` object. Its query entry had no corpus path. Both checkpoint-to-training-run relationships remain unverified. This report records the supplied cluster outputs.

## Next evidence

Look for a contemporaneous training manifest or log that identifies the checkpoint output, corpus digest and training revision for each historical run. For the observation file, the candidate digest above gives a precise lookup value. For the query checkpoint, the actual input corpus is still unknown. Keep private row-level evidence on the evaluator side.
