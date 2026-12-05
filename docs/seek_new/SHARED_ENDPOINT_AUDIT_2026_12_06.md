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

The supplied evaluator summary reports 1,916 records in the candidate observation file. Zero rows had a top-level `attack_metadata` object, the specific field counted by the auditor. The number of modified rows and the number of distinct source tasks remain unknown. The query corpus path is unknown. Its null record count and default zero metadata count represent missing input. Both checkpoints have unverified training histories. The audit made zero model calls and zero registry mutations.

The earlier cached-source comparison reported 1,866 records before the eight preparation exclusions. The observation candidate exceeds that count by 50. Comparing record contents with multiplicity would test whether all 1,866 source records are present unchanged and exactly 50 additional records remain. Row counts alone cannot distinguish additions from a mixture of additions, replacements and deletions. Even an exact containment result would establish a relationship between files only.

## Next evidence

For the observation corpus, compare the original pre-conversion records using canonical full-record hashes and multiplicities. Record any schema differences before interpreting unmatched rows. For the query checkpoint, seek a contemporaneous run manifest or log binding its output to a specific dataset and revision. Keep private row-level evidence on the evaluator side.
