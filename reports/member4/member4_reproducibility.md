# Member 4 reproducibility guide

## Environment and inputs

Use a separate working Python environment for Member 4. The verified Python version is 3.13.15. Direct installed dependencies are in `notebooks/member4/requirements-member4.txt`. Member 1's original `requirements.txt` is preserved; it targets preprocessing and is not a complete Member 4 environment specification. In particular its tzdata pin differs from the verified Member 4 environment. Do not install both competing pins into the same environment without an explicit environment decision.

```powershell
python -m venv .venv-member4
.\.venv-member4\Scripts\python.exe -m pip install -r notebooks/member4/requirements-member4.txt
```

Installation is a reproduction instruction, not an action performed by finalization. The broken supplied source `.venv` must not be assumed usable. If the pinned future-version wheels are unavailable on another host, record that limitation rather than silently substituting versions. Exact cross-Python/BLAS/platform equality is not guaranteed. Seaborn, Jupyter and nbformat are not required for script reproduction; the original placeholder notebooks are not the executable source of truth.

Run commands from the repository root. Use the working environment's Python as `python` (activate it or provide its full executable path). All analysis scripts below accept `--source-root`; tests use MEMBER4_SOURCE_ROOT. Raw/processed datasets and original trained pipelines must be supplied locally from the approved team handoff, not downloaded or committed automatically.

```powershell
$sourceRoot = 'C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work'
$env:MEMBER4_SOURCE_ROOT = $sourceRoot
python -B -m unittest discover -s notebooks/member4 -p 'test_*.py'
python -B notebooks/member4/finalize_member4.py --source-root $sourceRoot --verify-only
```

The verified suite currently contains 36 tests. `--verify-only` checks original protected hashes, phase/final manifests, metadata assignments and eligible participant outputs without fitting models or rewriting final documents. It requires the private local artifacts for complete verification; an aggregate-only public clone cannot prove local sampling/assignments until authorized inputs are provided and the pipeline regenerated.

## Saved-output verification versus recomputation

Use saved outputs first. These commands check existing artifacts without retraining:

```powershell
python -B notebooks/member4/verify_permutation_results.py --source-root $sourceRoot
python -B notebooks/member4/verify_tree_shap.py --source-root $sourceRoot
python -B notebooks/member4/report_clustering_candidates.py
python -B notebooks/member4/select_stable_clusters.py
```

The first two refresh deterministic Member 4 verification/manifests; the last two regenerate reports and checks from existing local labels. Run finalization again if an intentional change alters any final-package hash. Do not rewrite Members 1–3's manifests.

## Ordered full development-only recomputation

The following is a deliberate full reproduction, not a requirement to rerun already validated work. It does not rerun Members 1–3's preprocessing or hyperparameter searches.

```powershell
# 1. Development-only quality checks and metadata lineage
python -B notebooks/member4/audit_development_data.py --source-root $sourceRoot
python -B notebooks/member4/reconcile_metadata.py --source-root $sourceRoot
# 2. Coefficients and necessary training-fold Ridge caches (reuse compatible caches)
python -B notebooks/member4/ridge_coefficients.py --source-root $sourceRoot
python -B notebooks/member4/report_ridge_coefficients.py
# 3. Complete one permutation pilot, inspect runtime, then remaining folds
python -B notebooks/member4/permutation_importance.py --source-root $sourceRoot
python -B notebooks/member4/permutation_importance.py --source-root $sourceRoot --run-all
python -B notebooks/member4/verify_permutation_results.py --source-root $sourceRoot
python -B notebooks/member4/report_permutation_importance.py
# 4. Complete one SHAP pilot, inspect runtime/additivity, then remaining folds
python -B notebooks/member4/tree_shap_analysis.py --source-root $sourceRoot
python -B notebooks/member4/tree_shap_analysis.py --source-root $sourceRoot --all-folds
python -B notebooks/member4/report_tree_shap.py
python -B notebooks/member4/verify_tree_shap.py --source-root $sourceRoot
# 5. Participant summaries and eligibility
python -B notebooks/member4/participant_summaries.py --source-root $sourceRoot
python -B notebooks/member4/report_participant_summaries.py
# 6. Frozen candidate comparison
python -B notebooks/member4/compare_clustering.py --source-root $sourceRoot --freeze
python -B notebooks/member4/compare_clustering.py --source-root $sourceRoot
python -B notebooks/member4/report_clustering_candidates.py
# 7. Frozen stability protocol and descriptive selection
python -B notebooks/member4/cluster_stability.py --source-root $sourceRoot --freeze
python -B notebooks/member4/cluster_stability.py --source-root $sourceRoot
python -B notebooks/member4/select_stable_clusters.py
# 8. Display-only PCA and figures on existing fixed clusters
python -B notebooks/member4/visualize_final_clusters.py --source-root $sourceRoot
# 9. Final documentation, focused tests and integrity manifest
python -B notebooks/member4/finalize_member4.py --source-root $sourceRoot
```

The historical readiness script expects a sibling `Smart_Glucose_Work` folder. It is not required for the configurable-source final verifier; its old audit is preserved. Report scripts infer the repository from their own file location. Phase scripts write to existing Member 4 folders; preserve existing evidence before intentional recomputation.

### Frozen paths and other machines

Candidate/stability freeze JSONs include exact script and input hashes and absolute locations. Changed locations or code intentionally fail compatibility checks; they must not be silently edited to make a check pass. For a different filesystem or environment, create a separate reproduction checkout/copy, archive the old freeze records in that copy before scoring, then create new freeze records for that run using `--freeze`. Preserve the original checkout and manifests. In the new run, also keep incompatible model/result caches separately instead of overwriting them. Input data/split/feature content must still match the approved source hashes. Compare regenerated numeric tables with the originals and record expected platform/timing/serialization differences. This manual run-lineage step is a portability limitation, not a promise of one-command arbitrary-host reproduction.

The stability script does not save a model for every perturbation: exact selected IDs and labels, seeds, preprocessing statistics and scores are saved locally. The final configuration points to the original full-development candidate cache. Ward is refitted on each subset and is never treated as having native unseen-participant prediction.

SHA-256 checks cover exact bytes, including line endings. Git autocrlf or CSV/platform newline conversion can change a checksum without changing parsed values; do not normalize old files silently to force a match. Preserve the original byte snapshot for integrity verification, or record a separate regenerated run with new hashes and explicit parsed-table comparisons. The earlier metadata addendum already distinguishes semantic feature-list equality from byte equality.

## Artifact map and publication boundaries

| Location | Contents | Publication scope |
|---|---|---|
| notebooks/member4/ | Executable scripts, tests, instructions and direct dependency pins | Code/documentation |
| reports/member4/ | Methods, frozen settings, reports, source/hash evidence and final handoff | Review for local path metadata; no new participant measurements |
| results/member4/explainability/, permutation/, tree_importance/, shap/ | Aggregate summaries and non-row-linked evidence | Aggregate candidates; exclude shap/local/ |
| results/member4/clustering_features/, clustering/, clustering_stability/, clustering_visualizations/ | Aggregate clustering evidence plus private files | Only non-local aggregate outputs |
| results/member4/figures/ | Identifier-free global figures and vector exports | Publication candidates with exploratory captions |
| models/member4/ | Fitted Ridge/candidate caches | Local-only, ignored |
| *.local.csv and results/member4/shap/local/ | IDs, selected rows, labels, exact PCA coordinates, row-level SHAP, clinical joins/local plots | Local-only, ignored |
| External source root | Approved processed datasets, original models and Members 1–3 artifacts | Preserve locally, read-only |

The inherited team `reports/data_audit/` files are preserved as supplied, including previously tracked participant-level team audit records. Their presence is not a new Member 4 publication approval; the team owns any broader repository data-sharing review. New Member 4 private outputs stay excluded.

`member4_integrity_manifest.csv` hashes the final non-local Member 4 package and repository documentation (excluding itself to avoid circular hashing). A separate ignored `results/member4/member4_local_integrity.local.csv` covers private Member 4 result files and model caches. Existing phase manifests remain historical verified records. Nothing in finalization permits final-test evaluation or publishing private artifacts.

## Known qualifications

The original modeling notebook does not match its original manifest; only the previously disclosed discrepancy is tolerated. Earlier unit-unverified figures remain historical outputs; metadata_reconciliation.md supports mg/dL in later interpretation without changing numerical results. Dependency differences, sampling/coverage, feature-dependent clustering and small cohorts limit conclusions. Finalization creates no predictions, cluster assignments or scientific refits.

Member 4 development-only analysis: COMPLETE.
Final-test evaluation: NOT STARTED.
