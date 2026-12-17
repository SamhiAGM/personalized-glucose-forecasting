# Member 4 participant-summary construction

Coverage and missingness rules were saved in `clustering_feature_plan.json` before calculating real participant summaries. This stage constructs summaries only: model fits, clustering fits and predictions are zero. Shanghai and CGMacros remain separate.

## Predeclared eligibility

- At least 48 observed-slot hours, computed as valid retained glucose rows × nominal interval. This is not recording span or measured sensor wear-time.
- At most 5% invalid glucose readings; valid means numeric, finite and >0. No diagnostic glucose thresholds or interpolation are used.
- At least 48 gap-free 15-minute pairs and at least 80% valid pairs among index-eligible positions (N − horizon rows).
- At least two recorded dates with >=4 observed-slot daytime hours and >=4 observed-slot nighttime hours each.
- Invalid timestamps or duplicate timestamps exclude the entire participant, explicitly. Original source order is retained on disk; a sorted working copy is used for summary calculations.
- All four primary features must be finite. No participant-level feature imputation; missing primary values are explicitly excluded.

Glucose/target dictionaries support mg/dL, but the target and target timestamp are not projected into feature calculations. The loader filters locked participants first; the constructor separately checks exact allowed membership and selects only participant ID, timestamp, current glucose and recorded meal indicator. Clinical variables are processed separately for later descriptions, never included in clustering predictors.

## Dataset outcomes

### shanghai

Eligible: **80/80**; excluded: **0**. Exclusion reason counts (a participant can have multiple reasons): `{}`. Every excluded ID and its reasons are retained in the ignored local coverage/exclusion CSV.

Primary predictors: mean_glucose_mg_dl, sd_glucose_mg_dl, mean_absolute_change_15min_mg_dl, day_minus_night_glucose_mg_dl. Redundancy exclusions: `[]`.

Observed-slot hours range 60.25–926.50; paired day/night dates range 2–39. There are 91,727 valid 15-minute pairs and 17 gaps exceeding twice nominal cadence. Sorted 2 backwards source-order steps. No change calculation crosses an off-cadence gap, missing reading or invalid reading.

Eligible primary missing cells: 0. Stricter coverage (>=96 slot hours, >=3 paired dates) would retain 76 current eligible participants. The rule is a sensitivity plan, not a post hoc replacement of primary eligibility.

Invalid timestamp rows: 0; duplicate timestamp extra rows: 0; invalid/missing/nonpositive glucose rows: 0. Missing/nonfinite primary feature counts before and after eligibility are saved in shanghai_construction_missingness.csv.

Clinical descriptions found 9 inconsistent participant/feature pairs. Distinct nonmissing values are counted; a single value is provided only when consistent. Missing or inconsistent records are flagged rather than averaged into an invented stable clinical value.

Meal screen: 3090 recorded events; 2755 complete isolated response windows; 280 events rejected for another recorded event within ±120 minutes and 55 rejected for incomplete/invalid windows. Rejections use overlap-first precedence. Participants with >=5 qualifying windows: 80/80 (100.0%). Secondary meal feature table created: **True**.

Largest absolute primary-feature Pearson correlation: mean_glucose_mg_dl versus sd_glucose_mg_dl, r=0.741. This is an exploratory redundancy diagnostic across participants, not a significance test.

### cgmacros

Eligible: **35/36**; excluded: **1**. Exclusion reason counts (a participant can have multiple reasons): `{"insufficient_observed_slot_hours": 1, "insufficient_gap_free_pair_fraction": 1, "insufficient_paired_day_night_dates": 1}`. Every excluded ID and its reasons are retained in the ignored local coverage/exclusion CSV.

Primary predictors: mean_glucose_mg_dl, sd_glucose_mg_dl, day_minus_night_glucose_mg_dl. Redundancy exclusions: `[{"feature": "mean_absolute_change_15min_mg_dl", "correlated_with": ["sd_glucose_mg_dl"], "correlations": {"sd_glucose_mg_dl": 0.906629454854045}}]`.

Observed-slot hours range 30.68–292.25; paired day/night dates range 1–13. There are 532,186 valid 15-minute pairs and 735 gaps exceeding twice nominal cadence. Sorted 0 backwards source-order steps. No change calculation crosses an off-cadence gap, missing reading or invalid reading.

Eligible primary missing cells: 0. Stricter coverage (>=96 slot hours, >=3 paired dates) would retain 35 current eligible participants. The rule is a sensitivity plan, not a post hoc replacement of primary eligibility.

Invalid timestamp rows: 0; duplicate timestamp extra rows: 0; invalid/missing/nonpositive glucose rows: 0. Missing/nonfinite primary feature counts before and after eligibility are saved in cgmacros_construction_missingness.csv.

Clinical descriptions found 0 inconsistent participant/feature pairs. Distinct nonmissing values are counted; a single value is provided only when consistent. Missing or inconsistent records are flagged rather than averaged into an invented stable clinical value.

Meal screen: 1358 recorded events; 973 complete isolated response windows; 369 events rejected for another recorded event within ±120 minutes and 16 rejected for incomplete/invalid windows. Rejections use overlap-first precedence. Participants with >=5 qualifying windows: 35/35 (100.0%). Secondary meal feature table created: **True**.

Largest absolute primary-feature Pearson correlation: mean_glucose_mg_dl versus sd_glucose_mg_dl, r=0.839. This is an exploratory redundancy diagnostic across participants, not a significance test.

## Redundancy refinement before clustering

The original four-candidate plan and coverage rules remain preserved. After candidate construction, CGMacros SD versus absolute 15-minute change had r=0.906629. A separate clustering_redundancy_refinement.json explicitly records a post-construction/pre-clustering refinement: retain level, SD and day/night pattern first; drop later candidates with absolute Pearson r>0.90 to an already retained feature. The rule retains all four Shanghai dimensions and three CGMacros dimensions. The change remains in the local all-participant candidate table for sensitivity. This refinement was not predeclared in the original plan and is not described as such; it uses no clustering results or prediction targets.

Candidate and retained correlation matrices are both saved. Before future fitting, freeze these active sets and compare the original candidate set or replace CGMacros SD with change as a documented sensitivity, without adding redundant variability dimensions to the primary matrix.

## Meal-response decision and limitations

Responses use current_glucose at exact observed timestamps, never target_glucose_30min. Baseline is the mean over −15..0 minutes, and the complete 0..120-minute curve supplies time-average and peak increments. Every nominal-grid observation must be present and valid; no long-gap interpolation. At least five valid isolated events per participant are required. A secondary table is created only when >=80% of primary-eligible participants meet that criterion (and at least two qualify); it contains only the qualifying subset and missing responses are never set to zero.

These are associations around recorded meal events, not causal meal effects. Missed meals, treatment/activity, overlapping responses and forecasting-row filtering can affect them. A meal at t marks an observed event, not guaranteed standardized intake. The strict complete-window screen may disproportionately reject sparse Shanghai meals or gaps; support must be reassessed on more complete event/sensor sources if this screen fails. Meal indicators alone never enter the primary pattern matrix.

## Coverage-aware sensitivity plan

1. Stricter coverage: >=96 observed-slot hours and >=3 paired day/night dates; report excluded participants before clustering.
2. Replace SD with CV or IQR one at a time; never append both as additional primary variability dimensions.
3. Repeat participant profiles on dates with >=20 observed-slot hours, weighting retained dates equally; require >=2 such dates and disclose coverage losses.
4. Inspect association of each feature with observed coverage, retained-row count and gap fraction; report selection sensitivity without optimizing for cluster separation.
5. If meal response qualifies, evaluate as a separate secondary configuration on a clearly documented common eligible subset; do not fill unavailable responses with zero.

Coverage correlations with primary features are saved descriptively. They are not used to optimize clustering. Continuous observation is never assumed between the first and last timestamp. Recorded-day means can overweight observed periods when data are uneven; complete-day equal-weight sensitivity addresses this. SD and CV describe observed values rather than duration-weighted physiology. Short-horizon pairs overlap at one-minute cadence, so pair counts are not independent sample sizes. Shanghai session IDs are absent from final ML-ready files; cadence segmentation cannot prove original session identity if an unmarked session boundary has no temporal gap.

## Outputs, checks and reproduction

Local-only files: primary and all-participant tables, participant coverage/exclusions, meal-response screening/qualifying secondary tables and clinical descriptions, all ending `.local.csv`. Public candidates: feature dictionary, aggregate missingness, feature/coverage correlations and this report. Exact participant IDs are never published in new summaries.

Eight synthetic tests passed: no differences across gaps/invalid readings; complete intervening history for 15-minute changes at one-minute cadence; timestamp sorting and target/prediction invariance; locked-ID rejection; explicit duplicate/coverage exclusions; complete measured meal-response windows; identifier-free primary-matrix selection with extra-column rejection; and redundant-dynamics filtering before any clustering.

```powershell
python -B notebooks/member4/test_participant_summaries.py
python -B notebooks/member4/participant_summaries.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
python -B notebooks/member4/report_participant_summaries.py
```

Protected source files: 252; changes: 0. Cached model/sidecar files: 20; changes: 0. Earlier integrity manifests and reports are unchanged. No data preprocessing was rerun, no clustering models were fitted, and no commit or push was performed.

**Participant summaries: COMPLETE. Cluster selection and fitting: NOT STARTED. Final-test evaluation: NOT STARTED.**
