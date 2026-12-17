# Development-only execution report

Run began 6 December 2026 (Asia/Colombo). Exact recorded timestamps, commands and durations are retained in logs and summaries. This report is generated from saved run outputs, not assumed completion.

Base repository commit: `24bacba12d0517d29cdf42c6db05f82d73b21834`. Final successful run: `20261206-235214`. Original source and repository artifacts remain unchanged. No commit, push or merge was performed.

## Outcome

**Processed-data partial recomputation and comprehensive saved-output verification: PASS. Full raw-to-results reproduction: BLOCKED.** Raw files remain absent at the inspected configured locations. No raw-data preprocessing or original hyperparameter search was executed. The authoritative-modeling-notebook discrepancy remains unresolved.

## Completed and reused stages

| Area | Actual execution | Reused evidence / restriction |
|---|---|---|
| Member 1 | Processed-file hashes, approved features, missingness, exact horizons and coverage relationships checked | Raw preprocessing blocked; no invented raw lineage |
| Member 2 | Reconstructed 12 saved model means from five-fold tables; recomputed persistence and cached all-feature Ridge validation metrics | No original notebook execution, search or retraining of trees/KNN/SVR |
| Member 3 | Verified all 55 fold-result summaries; replayed all-feature results for ten cached folds; two fixed subset checks | Two subset fits in total across attempts, not all 55 fits |
| Ridge coefficients | Reconstructed two saved and ten fold coefficient mappings plus prediction reconstruction | Original/fold model hashes, hyperparameters, input order and participant membership checked |
| Permutation / block sensitivity | Original verifier checked all 7,300 repeats, negative values, blocks and fold/aggregate arithmetic | No new shuffling or prediction computation for permutations |
| Tree importance | Re-extracted and aggregated importance from four original trees | Existing development-fitted models only; no training |
| SHAP | Replayed original verifier and reconstructed all 2,784 independent-linear contributions/background expectations from actual development inputs | Existing training backgrounds and held-out selections; no new explainer choice or sampling |
| Participant summaries | Rebuilt 116 development participant candidate profiles and meal screens, coverage/exclusions and 115 eligible primary rows | Original rules/features retained; private row-linked output only |
| Candidate clustering | Recomputed scores for 20 cached partitions using regenerated participant features; checked scaler scope and K-Means predictions | No cluster fits; no Ward predict calls |
| Stability | Recomputed 1,196 reference ARIs and 792 shared-subsample ARIs; reconstructed sensitivity summaries | All perturbation fits reused; membership only compared on shared development IDs |
| Profiles / visual evidence | Recomputed fixed-cluster original-unit profiles and two display-only PCA transforms, comparing variance and sign-aligned coordinates | Existing figures retained and hash-verified; no new final assignments or feature selection |

## Numeric comparisons

| Check | Maximum absolute difference from saved evidence |
|---|---:|
| Cached Ridge validation metrics | 8.27249e-12 |
| Two subset replay metrics | 5.35394e-12 |
| Coefficient table values | 5.68434e-14 |
| Analytic SHAP contributions | 0 |
| SHAP additivity residual | 6.82121e-13 |
| Tree importance | 1.11022e-16 |
| Primary participant features | 2.84217e-14 |
| Candidate silhouette / DBI | 2.22045e-16 |
| Selected cluster profiles | 1.42109e-14 |
| PCA explained variance | 2.77556e-17 |
| Sign-aligned PCA coordinates | 8.88178e-16 |

Numeric evidence comparisons use atol=1e-8, rtol=1e-9, except metrics atol=1e-6/rtol=1e-8 and SHAP atol=1e-7/rtol=1e-9. ARIs use 1e-12 tolerances. These numerical tolerances address floating-point serialization and computation, not statistical uncertainty. Actual discrepancies above are reported rather than rounded to zero.

## Bounded subset replay

Shanghai glucose_plus_meal fold 1 and CGMacros glucose_only fold 1 matched their saved metrics. Exactly two subset models were fitted across attempts. The Shanghai fit was recovered after the comparison-adapter failure and validated against unchanged parameters, feature order and training-preprocessor statistics. Its full failed data stage provided a runtime upper bound of 18.2998 seconds, below the declared 60-second pilot gate. CGMacros fit/predict took 1.2844 seconds. No tuning was performed.

## Tests, integrity and failures

- First gate: 36 existing focused tests, six readiness safeguards and the saved final verifier passed.
- All 252 protected source hashes and all 480 snapshot/original files passed final integrity checks.
- Historical public/private scientific manifests remain unchanged. Original cached model bytes and selected assignment bytes remain unchanged.
- Initial attempt stopped on a comparison-adapter failure: pandas inferred different string dtypes for empty exclusion reasons. A separate diagnostic confirmed zero value differences and identical eligibility. The adapter now compares normalized text values; it did not alter source exclusions, thresholds or results. The failed summary/log remains preserved.
- Existing verifier code was reused without modification. Its Path-based writes were intercepted and placed under verifier_writes in this new run, leaving historical reports/manifests intact. Those redirected manifest files are replay receipts, not replacements for the historical scientific inventories.

## Reproduction

The local run first executed private-workspace preparation, the guarded verification runner and six readiness safeguard tests. The replay then used the original private execute_development.py and a second invocation with an explicit recovery-model directory after the documented text-dtype issue. Full local commands/logs remain private.

The published replay is the same computation with an explicit private `--workspace` argument and a guard against repository-local outputs. See tools/member4_readiness/README.md. No claim is made that every original model search or perturbation fit was rerun.

## Runtime and local artifact inventory

| Successful stage | Seconds | Status |
|---|---:|---|
| initial_integrity | 1.7885 | PASS |
| saved_permutation_and_shap_verifiers | 21.0604 | PASS |
| members2_3_saved_metric_aggregation | 0.3843 | PASS |
| development_data_coefficients_metrics_participants_trees_shap | 53.5181 | PASS |
| cached_clustering_stability_profiles_pca | 13.8121 | PASS |
| final_integrity | 1.9442 | PASS |

Original environment pins were reused; no dependencies were installed/upgraded. Each run folder contains machine-readable execution_summary.json, aggregate comparison CSVs, private regenerated .local.csv participant tables, local subset-model caches and redirected verification receipts. The whole workspace stays private and ignored. Row-level predictions were not exported; only development aggregate metrics were saved.

## Remaining blockers and limits

1. Authorized raw inputs and a scoped raw-processing reproduction are still missing.
2. The supplied original modeling notebook does not match the historical manifest. Its cause requires team clarification; saved model integrity is independently verified.
3. The original hyperparameter searches, remaining subset fits and every perturbation fit were not repeated because compatible saved evidence exists. Their complete numerical regeneration is not claimed.
4. A standalone hermetic installation and generalized legacy training runner remain future work; the current environment is the previously checked working environment.
5. Correlated predictors, independent SHAP, recording coverage, modest cohorts and feature-sensitive clusters continue to limit interpretation. These results establish neither clinical validation nor causal/diagnostic conclusions.

Final-test evaluation: NOT STARTED.
