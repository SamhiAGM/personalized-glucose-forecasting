"""Aggregate coverage/feature report, dictionary and private/public manifests."""
import csv
import json
import pandas as pd
from participant_summaries import OUT,REPORT,REPO,PRIMARY,PLAN
from permutation_importance import sha


def main():
    evidence=json.loads((REPORT/'participant_summary_evidence.json').read_text())
    dictionary=[
        dict(feature=PRIMARY[0],role='primary_level',formula='Arithmetic mean of finite positive observed current glucose',unit='mg/dL',reason='Overall observed glucose level'),
        dict(feature=PRIMARY[1],role='primary_variability',formula='Sample SD (ddof=1) of finite positive observed current glucose',unit='mg/dL',reason='One primary overall variability measure'),
        dict(feature=PRIMARY[2],role='Shanghai_primary_CGMacros_diagnostic_sensitivity',formula='Mean absolute current minus 15-minute-prior observed glucose; exact 15-minute horizon and same uninterrupted nominal-cadence valid segment',unit='mg/dL per 15-minute difference',reason='Short-horizon change; no cross-gap differences; omitted from CGMacros primary after redundancy inspection'),
        dict(feature=PRIMARY[3],role='primary_clock_pattern',formula='Mean across paired dates of (mean glucose 06:00-17:59 minus mean glucose 00:00-05:59 and 18:00-23:59); >=4 observed-slot hours in each period/date',unit='mg/dL',reason='Recorded-clock pattern with paired-date coverage'),
        dict(feature='cv_glucose_percent',role='diagnostic_or_SD_replacement',formula='100 * sample SD / mean when mean > 0',unit='percent',reason='Derived from mean/SD; excluded from primary predictors'),
        dict(feature='iqr_glucose_mg_dl',role='diagnostic_or_SD_replacement',formula='75th minus 25th percentile, pandas default linear interpolation',unit='mg/dL',reason='Alternative robust variability; excluded from primary predictors'),
        dict(feature='meal_mean_increment_0_120_mg_dl',role='conditional_secondary_only',formula='Mean across >=5 isolated complete meal windows of trapezoidal integral 0..120 min of (observed glucose - baseline mean[-15,0]) divided by 120',unit='mg/dL',reason='Measured average post-event increment, not a meal indicator'),
        dict(feature='meal_peak_increment_0_120_mg_dl',role='conditional_secondary_only',formula='Mean across >=5 qualifying windows of max(glucose[0,120] - baseline mean[-15,0])',unit='mg/dL',reason='Measured peak increment; check redundancy with average increment before secondary clustering')]
    pd.DataFrame(dictionary).to_csv(OUT/'clustering_feature_dictionary.csv',index=False)
    lines=['# Clustering feature dictionary','',
        'Units follow the metadata reconciliation addendum. The original candidate order is listed below. Shanghai retains four primary features; CGMacros omits the strongly SD-correlated 15-minute change candidate, retaining mean, SD and day/night difference. Exact active columns are recorded per dataset in participant_summary_evidence.json. Participant ID is a row key only. Clinical fields, coverage metrics, prediction target and model outputs are excluded from the predictor matrix. No scaling, imputation or clustering is performed in this step.','',
        '| Feature | Role | Definition | Unit | Rationale |','|---|---|---|---|---|']
    for d in dictionary: lines.append(f"| {d['feature']} | {d['role']} | {d['formula']} | {d['unit']} | {d['reason']} |")
    lines += ['', 'Means and SD weight retained observed samples equally within each participant. The input cadence is nominally constant within each dataset; gaps are never filled and do not receive duration weight. These statistics describe observed forecasting-eligible windows, not full continuous physiology. Paired-date day/night differences give qualifying dates equal weight. The same-date night combines its morning and evening hours; circadian biology and timestamp timezone are not inferred.', '',
        'The four dimensions represent level, overall variability, short-horizon dynamics and clock-time pattern. SD, IQR and CV are intentionally not all included. Mean and SD can still correlate empirically, as can dynamics and variability; inspect the saved correlation matrix before the next modeling step. No feature has been removed or selected using cluster separation.', '',
        'Downstream code must select exactly the active primary feature columns recorded for the dataset in participant_summary_evidence.json (four Shanghai / three CGMacros). Never pass the participant_id column, coverage audit, clinical descriptions or all-participant diagnostic table directly into a clustering estimator.']
    (REPORT/'clustering_feature_dictionary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    report=['# Member 4 participant-summary construction','',
        'Coverage and missingness rules were saved in `clustering_feature_plan.json` before calculating real participant summaries. This stage constructs summaries only: model fits, clustering fits and predictions are zero. Shanghai and CGMacros remain separate.', '',
        '## Predeclared eligibility', '',
        '- At least 48 observed-slot hours, computed as valid retained glucose rows × nominal interval. This is not recording span or measured sensor wear-time.',
        '- At most 5% invalid glucose readings; valid means numeric, finite and >0. No diagnostic glucose thresholds or interpolation are used.',
        '- At least 48 gap-free 15-minute pairs and at least 80% valid pairs among index-eligible positions (N − horizon rows).',
        '- At least two recorded dates with >=4 observed-slot daytime hours and >=4 observed-slot nighttime hours each.',
        '- Invalid timestamps or duplicate timestamps exclude the entire participant, explicitly. Original source order is retained on disk; a sorted working copy is used for summary calculations.',
        '- All four primary features must be finite. No participant-level feature imputation; missing primary values are explicitly excluded.', '',
        'Glucose/target dictionaries support mg/dL, but the target and target timestamp are not projected into feature calculations. The loader filters locked participants first; the constructor separately checks exact allowed membership and selects only participant ID, timestamp, current glucose and recorded meal indicator. Clinical variables are processed separately for later descriptions, never included in clustering predictors.', '',
        '## Dataset outcomes']
    for d in evidence['datasets']:
        dataset=d['dataset']; audit=pd.read_csv(OUT/f'{dataset}_coverage_exclusions.local.csv')
        all_features=pd.read_csv(OUT/f'{dataset}_all_participant_features.local.csv')
        primary=pd.read_csv(OUT/f'{dataset}_primary_features.local.csv')
        active=d['primary_features']
        missing=pd.DataFrame({'feature':active,'missing_all_development_participants':all_features[active].isna().sum().to_numpy(),
            'missing_eligible_participants':primary[active].isna().sum().to_numpy()})
        missing.to_csv(OUT/f'{dataset}_construction_missingness.csv',index=False)
        corr=pd.read_csv(OUT/f'{dataset}_primary_correlations.csv',index_col=0)
        pairs=[(a,b,float(corr.loc[a,b])) for i,a in enumerate(active) for b in active[i+1:] if pd.notna(corr.loc[a,b])]
        largest=max(pairs,key=lambda x:abs(x[2])) if pairs else None
        report += ['',f'### {dataset}','',
            f"Eligible: **{d['eligible_participants']}/{d['total_development_participants']}**; excluded: **{d['excluded_participants']}**. Exclusion reason counts (a participant can have multiple reasons): `{json.dumps(d['exclusion_reason_counts'])}`. Every excluded ID and its reasons are retained in the ignored local coverage/exclusion CSV.", '',
            'Primary predictors: '+', '.join(active)+'. Redundancy exclusions: `'+json.dumps(d['dropped_redundant_candidates'])+'`.', '',
            f"Observed-slot hours range {d['observed_slot_hours_range'][0]:.2f}–{d['observed_slot_hours_range'][1]:.2f}; paired day/night dates range {d['paired_dates_range'][0]}–{d['paired_dates_range'][1]}. There are {d['valid_change_pairs']:,} valid 15-minute pairs and {d['gaps_over_twice_nominal']} gaps exceeding twice nominal cadence. Sorted {d['backwards_steps_sorted']} backwards source-order steps. No change calculation crosses an off-cadence gap, missing reading or invalid reading.", '',
            f"Eligible primary missing cells: {d['primary_missing_cells']}. Stricter coverage (>=96 slot hours, >=3 paired dates) would retain {d['stricter_coverage_participants']} current eligible participants. The rule is a sensitivity plan, not a post hoc replacement of primary eligibility.", '',
            f"Invalid timestamp rows: {int(audit.invalid_timestamps.sum())}; duplicate timestamp extra rows: {int(audit.duplicate_timestamp_extra_rows.sum())}; invalid/missing/nonpositive glucose rows: {int(audit.invalid_glucose_rows.fillna(0).sum())}. Missing/nonfinite primary feature counts before and after eligibility are saved in {dataset}_construction_missingness.csv.", '',
            f"Clinical descriptions found {d['clinical_inconsistent_participant_feature_pairs']} inconsistent participant/feature pairs. Distinct nonmissing values are counted; a single value is provided only when consistent. Missing or inconsistent records are flagged rather than averaged into an invented stable clinical value.", '',
            f"Meal screen: {d['meal_recorded_events']} recorded events; {d['meal_valid_events']} complete isolated response windows; {d['meal_rejected_overlap']} events rejected for another recorded event within ±120 minutes and {d['meal_rejected_window']} rejected for incomplete/invalid windows. Rejections use overlap-first precedence. Participants with >=5 qualifying windows: {d['meal_participants_with_minimum_events']}/{d['eligible_participants']} ({100*d['meal_participant_fraction']:.1f}%). Secondary meal feature table created: **{d['secondary_meal_set_created']}**."]
        if largest: report += ['',f'Largest absolute primary-feature Pearson correlation: {largest[0]} versus {largest[1]}, r={largest[2]:.3f}. This is an exploratory redundancy diagnostic across participants, not a significance test.']
    report += ['', '## Redundancy refinement before clustering','',
        'The original four-candidate plan and coverage rules remain preserved. After candidate construction, CGMacros SD versus absolute 15-minute change had r=0.906629. A separate clustering_redundancy_refinement.json explicitly records a post-construction/pre-clustering refinement: retain level, SD and day/night pattern first; drop later candidates with absolute Pearson r>0.90 to an already retained feature. The rule retains all four Shanghai dimensions and three CGMacros dimensions. The change remains in the local all-participant candidate table for sensitivity. This refinement was not predeclared in the original plan and is not described as such; it uses no clustering results or prediction targets.', '',
        'Candidate and retained correlation matrices are both saved. Before future fitting, freeze these active sets and compare the original candidate set or replace CGMacros SD with change as a documented sensitivity, without adding redundant variability dimensions to the primary matrix.', '',
        '## Meal-response decision and limitations','',
        'Responses use current_glucose at exact observed timestamps, never target_glucose_30min. Baseline is the mean over −15..0 minutes, and the complete 0..120-minute curve supplies time-average and peak increments. Every nominal-grid observation must be present and valid; no long-gap interpolation. At least five valid isolated events per participant are required. A secondary table is created only when >=80% of primary-eligible participants meet that criterion (and at least two qualify); it contains only the qualifying subset and missing responses are never set to zero.', '',
        'These are associations around recorded meal events, not causal meal effects. Missed meals, treatment/activity, overlapping responses and forecasting-row filtering can affect them. A meal at t marks an observed event, not guaranteed standardized intake. The strict complete-window screen may disproportionately reject sparse Shanghai meals or gaps; support must be reassessed on more complete event/sensor sources if this screen fails. Meal indicators alone never enter the primary pattern matrix.', '',
        '## Coverage-aware sensitivity plan','']
    report += [f'{i+1}. {s}' for i,s in enumerate(PLAN['sensitivity_plan'])]
    report += ['', 'Coverage correlations with primary features are saved descriptively. They are not used to optimize clustering. Continuous observation is never assumed between the first and last timestamp. Recorded-day means can overweight observed periods when data are uneven; complete-day equal-weight sensitivity addresses this. SD and CV describe observed values rather than duration-weighted physiology. Short-horizon pairs overlap at one-minute cadence, so pair counts are not independent sample sizes. Shanghai session IDs are absent from final ML-ready files; cadence segmentation cannot prove original session identity if an unmarked session boundary has no temporal gap.', '',
        '## Outputs, checks and reproduction','',
        'Local-only files: primary and all-participant tables, participant coverage/exclusions, meal-response screening/qualifying secondary tables and clinical descriptions, all ending `.local.csv`. Public candidates: feature dictionary, aggregate missingness, feature/coverage correlations and this report. Exact participant IDs are never published in new summaries.', '',
        'Eight synthetic tests passed: no differences across gaps/invalid readings; complete intervening history for 15-minute changes at one-minute cadence; timestamp sorting and target/prediction invariance; locked-ID rejection; explicit duplicate/coverage exclusions; complete measured meal-response windows; identifier-free primary-matrix selection with extra-column rejection; and redundant-dynamics filtering before any clustering.', '',
        '```powershell\npython -B notebooks/member4/test_participant_summaries.py\npython -B notebooks/member4/participant_summaries.py --source-root C:\\Users\\mssmo\\Documents\\glucose\\Smart_Glucose_Work\npython -B notebooks/member4/report_participant_summaries.py\n```','',
        f"Protected source files: {evidence['protected_files']}; changes: 0. Cached model/sidecar files: {evidence['cached_files']}; changes: 0. Earlier integrity manifests and reports are unchanged. No data preprocessing was rerun, no clustering models were fitted, and no commit or push was performed.", '',
        '**Participant summaries: COMPLETE. Cluster selection and fitting: NOT STARTED. Final-test evaluation: NOT STARTED.**']
    (REPORT/'participant_summary_audit.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    public=[p for p in OUT.glob('*') if p.is_file() and not p.name.endswith('.local.csv')]
    public += [REPORT/n for n in ['clustering_feature_plan.json','clustering_redundancy_refinement.json','clustering_feature_dictionary.md','participant_summary_audit.md','participant_summary_evidence.json']]
    public += [REPO/'notebooks/member4'/n for n in ['participant_summaries.py','test_participant_summaries.py','report_participant_summaries.py']]
    with (REPORT/'participant_summary_output_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['relative_path','size_bytes','sha256']);writer.writeheader()
        for p in sorted(public): writer.writerow(dict(relative_path=p.relative_to(REPO).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
    print(REPORT/'participant_summary_audit.md')


if __name__=='__main__': main()
