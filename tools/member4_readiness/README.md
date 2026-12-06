# Guarded whole-project readiness tools

This supplements completed Member 4 development work. It prepares a private evidence snapshot and runs only preflight, focused tests and saved-output verification. Scientific training, preprocessing, clustering recomputation and final-test execution are disabled. `--plan` reports the stage gates; it does not claim that blocked stages are implemented.

## Prepare a fresh private workspace

From the repository root in PowerShell, use authorized local source artifacts and choose a new workspace outside both input folders:

```powershell
$sourceRoot = 'C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work'
$workspace = 'C:\Users\mssmo\Documents\glucose\readiness-review'

python -B tools/member4_readiness/prepare_workspace.py --source-root $sourceRoot --workspace $workspace
python -B tools/member4_readiness/run_project.py --plan
python -B -m unittest discover -s tools/member4_readiness -p 'test_*.py' -v
python -B tools/member4_readiness/run_project.py --workspace $workspace --verify-only
```

Select the verified Member 4 interpreter in VS Code before running these commands. On the audited machine Python 3.13.15 already has the exact direct Member 4 pins. No dependencies are installed automatically. For a separate clean environment, follow the existing Member 4 reproducibility guide and use `--python` when preparing the workspace. The supplied source virtual environment is broken; the repository virtual environment was missing numerical packages at the audit. Do not silently substitute package versions.

The runner's private `config.json` controls `project_root`, `source_root`, `original_repository`, `python` and child timeout. It sets `MEMBER4_SOURCE_ROOT` for tests and supplies `--source-root` for the verifier. Each stage checks original/snapshot bytes, captures child output in private logs, stops on nonzero exits/timeouts and writes a timestamped summary. `--stage preflight`, `--stage tests` and `--stage verify` are individually available. An implicit run-all is rejected.

The snapshot contains private local evidence and model caches needed for complete verification. It must not be published. Datasets and original model artifacts stay external. A public clone lacking authorized private artifacts cannot pass complete saved verification until those inputs are restored or properly reproduced. The workspace is ignored in its own local `.gitignore`; this is not access control. Existing recorded byte differences and absolute-path clustering freezes must be handled through a new reproduction lineage, not by changing historical records.

## Current whole-project blockers

- Raw folders were absent in the audited repository, source folder and other local clone; data elsewhere was not searched. Raw-to-results reproduction is blocked.
- Original modeling notebook differs from its manifest. Its ZIP copy matches the supplied notebook, so the cause remains unresolved.
- Original modeling notebook displays whole-cohort data and can create/write assignments. Do not use Run All under the development-only restriction.
- Member 3 scripts use relative paths and need an isolated development-loader adapter before retraining.
- Fresh Member 4 clustering computation needs a new path-specific freeze lineage. The current tool only verifies saved evidence.

Never commit local workspaces, logs, participant-linked selections or caches. This module has no final-test execution path.

## Bounded development replay

After the verification gate passes, the separately invoked replay can recompute development metrics, two predeclared Ridge subset checks, participant summaries and cached clustering diagnostics:

```powershell
python -B tools/member4_readiness/replay_development.py --workspace $workspace
```

This explicitly performs two small subset fits and two display-only PCA fits; it is not verification-only. It reuses ten Ridge fold caches, four original trees and existing clustering labels instead of repeating expensive searches/permutation/stability fits. It writes timestamped private runs outside the repository. Do not copy their contents into Git. The original source, snapshot, folds, freezes and assignments are hash-checked and remain unchanged. No final-test execution exists.

The recorded local replay passed; aggregate comparisons are in `results/member4/development_replay/` and its scope/limitations are in `reports/member4/development_replay_report.md`. Raw preprocessing and authoritative-notebook provenance remain blocked. A documented failed attempt arose from empty-string pandas dtypes, not different exclusions; the successful attempt reused the already-computed first subset fit. A recovery directory can be explicitly supplied with `--reuse-subset-root` only for that reviewed Shanghai subset.
