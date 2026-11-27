"""Gap-aware participant glucose summaries. No model fitting or target analysis."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data_access import load_development,require,FORBIDDEN
from permutation_importance import sha

REPO=Path(__file__).resolve().parents[2]
REPORT=REPO/'reports/member4'
OUT=REPO/'results/member4/clustering_features'
PLAN=json.loads((REPORT/'clustering_feature_plan.json').read_text())
PRIMARY=PLAN['primary_features']
REFINEMENT=json.loads((REPORT/'clustering_redundancy_refinement.json').read_text())


def ordered_glucose(group,step):
    """Return sorted grid plus validity; missing/invalid readings break segments."""
    work=group[['timestamp','current_glucose']].copy()
    work['timestamp']=pd.to_datetime(work.timestamp,errors='coerce')
    invalid_time=int(work.timestamp.isna().sum())
    duplicate=int(work.timestamp.dropna().duplicated().sum())
    require(not invalid_time and not duplicate,'Invalid or duplicate participant timestamps')
    work=work.sort_values('timestamp',kind='stable').reset_index(drop=True)
    work['glucose']=pd.to_numeric(work.current_glucose,errors='coerce')
    work['valid']=np.isfinite(work.glucose)&work.glucose.gt(0)
    delta=work.timestamp.diff().dt.total_seconds()/60
    adjacent=np.isclose(delta,step,rtol=0,atol=1e-6)&work.valid&work.valid.shift(fill_value=False)
    work['segment']=(~adjacent).cumsum()
    return work,delta,adjacent


def glucose_profile(group,step):
    reasons=[]; times=pd.to_datetime(group.timestamp,errors='coerce')
    diagnostic=dict(input_rows=len(group),invalid_timestamps=int(times.isna().sum()),
        duplicate_timestamp_extra_rows=int(times.dropna().duplicated().sum()),
        backwards_steps_before_sort=int(times.diff().dt.total_seconds().lt(0).sum()))
    if diagnostic['invalid_timestamps']: reasons.append('invalid_timestamp')
    if diagnostic['duplicate_timestamp_extra_rows']: reasons.append('duplicate_timestamp')
    if reasons:
        return {f:np.nan for f in PRIMARY},diagnostic,reasons,None
    work,delta,adjacent=ordered_glucose(group,step)
    good=work.loc[work.valid].copy(); glucose=good.glucose
    observed=len(good)*step/60
    invalid_fraction=1-len(good)/len(work)
    horizon_rows=15//step
    require(horizon_rows*step==15,'15-minute horizon must align to nominal step')
    lag=work.glucose.shift(horizon_rows)
    exact=(work.timestamp-work.timestamp.shift(horizon_rows)).dt.total_seconds().div(60).eq(15)
    pairs=exact&work.valid&work.valid.shift(horizon_rows,fill_value=False)&work.segment.eq(work.segment.shift(horizon_rows))
    changes=(work.glucose-lag).abs().loc[pairs]
    pair_fraction=len(changes)/max(1,len(work)-horizon_rows)
    day=(good.timestamp.dt.hour>=6)&(good.timestamp.dt.hour<18)
    good['date']=good.timestamp.dt.date.astype(str); good['day']=day
    daily=good.groupby(['date','day']).glucose.agg(['mean','size']).reset_index()
    paired=[]
    for date,g in daily.groupby('date'):
        by=g.set_index('day')
        if True in by.index and False in by.index:
            if by.loc[True,'size']*step/60>=PLAN['minimum_day_hours_per_paired_date'] and by.loc[False,'size']*step/60>=PLAN['minimum_night_hours_per_paired_date']:
                paired.append(float(by.loc[True,'mean']-by.loc[False,'mean']))
    mean=float(glucose.mean()); sd=float(glucose.std(ddof=1))
    features=dict(mean_glucose_mg_dl=mean,sd_glucose_mg_dl=sd,
        mean_absolute_change_15min_mg_dl=float(changes.mean()),
        day_minus_night_glucose_mg_dl=float(np.mean(paired)) if paired else np.nan)
    diagnostics=dict(diagnostic,valid_glucose_rows=len(good),invalid_glucose_rows=len(work)-len(good),
        invalid_glucose_fraction=invalid_fraction,observed_slot_hours=observed,
        adjacent_observed_hours=float(adjacent.sum()*step/60),
        recording_span_hours=float((work.timestamp.max()-work.timestamp.min()).total_seconds()/3600),
        off_cadence_intervals=int((delta.notna()&~np.isclose(delta,step,rtol=0,atol=1e-6)).sum()),
        gaps_over_twice_nominal=int(delta.gt(2*step).sum()),max_gap_minutes=float(delta.max()),
        observed_dates=good.date.nunique(),paired_dates=len(paired),valid_15min_pairs=len(changes),valid_pair_fraction=pair_fraction,
        cv_glucose_percent=100*sd/mean if mean>0 else np.nan,iqr_glucose_mg_dl=float(glucose.quantile(.75)-glucose.quantile(.25)),
        stricter_coverage_eligible=observed>=96 and len(paired)>=3,
        dates_with_20_slot_hours=int(good.groupby('date').size().mul(step/60).ge(20).sum()))
    if invalid_fraction>PLAN['maximum_invalid_glucose_fraction']: reasons.append('invalid_glucose_fraction')
    if observed<PLAN['minimum_observed_slot_hours']: reasons.append('insufficient_observed_slot_hours')
    if len(changes)<PLAN['minimum_valid_15min_pairs']: reasons.append('insufficient_15min_pairs')
    if pair_fraction<PLAN['minimum_valid_pair_fraction']: reasons.append('insufficient_gap_free_pair_fraction')
    if len(paired)<PLAN['minimum_paired_dates']: reasons.append('insufficient_paired_day_night_dates')
    if not np.isfinite(list(features.values())).all(): reasons.append('missing_primary_feature')
    return features,diagnostics,reasons,work


def meal_responses(group,step,work):
    """Measured increments; require complete observed window and isolated event."""
    empty=dict(recorded_events=0,valid_events=0,rejected_window=0,rejected_overlap=0,
               meal_mean_increment_0_120_mg_dl=np.nan,meal_peak_increment_0_120_mg_dl=np.nan)
    if work is None: return empty
    events=pd.to_datetime(group.loc[group.meal_event_at_t.eq(1),'timestamp']).sort_values().drop_duplicates()
    empty['recorded_events']=len(events)
    series=work.set_index('timestamp').glucose.where(work.set_index('timestamp').valid)
    means=[]; peaks=[]
    for event in events:
        overlap=((events-event).abs()<=pd.Timedelta(minutes=120))&events.ne(event)
        if overlap.any(): empty['rejected_overlap']+=1; continue
        grid=pd.date_range(event-pd.Timedelta(minutes=15),event+pd.Timedelta(minutes=120),freq=f'{step}min')
        window=series.reindex(grid)
        if window.isna().any(): empty['rejected_window']+=1; continue
        baseline=float(window.loc[:event].mean())
        post=window.loc[event:]
        # Trapezoidal mean increment on the complete regular 0..120 minute grid.
        increment=post.to_numpy()-baseline
        means.append(float(np.trapezoid(increment,dx=step)/120))
        peaks.append(float(increment.max()))
    empty['valid_events']=len(means)
    if len(means)>=PLAN['meal_minimum_valid_events_per_participant']:
        empty['meal_mean_increment_0_120_mg_dl']=float(np.mean(means))
        empty['meal_peak_increment_0_120_mg_dl']=float(np.mean(peaks))
    return empty


def construct(data):
    # Project required columns BEFORE any calculation; target, predictions and
    # clinical fields cannot enter profiles or meal-response construction.
    required=['participant_id','timestamp','current_glucose','meal_event_at_t']
    require(set(required).issubset(data.frame.columns),'Missing construction inputs')
    require(set(data.frame.participant_id)==set(data.development_ids),'Non-development or omitted participant')
    require(set(data.frame.participant_id).isdisjoint(data.locked_ids),'Locked participant in summaries')
    frame=data.frame.loc[:,required].copy()
    step=PLAN['nominal_step_minutes'][data.dataset]
    features=[]; audits=[]; meals=[]
    assignments=dict(zip(data.assignments.participant_id,data.assignments.validation_fold))
    for pid,group in frame.groupby('participant_id',sort=True):
        profile,diagnostic,reasons,work=glucose_profile(group,step)
        features.append(dict(participant_id=str(pid),**profile))
        audits.append(dict(participant_id=str(pid),validation_fold=int(assignments[pid]),eligible=not reasons,
            exclusion_reasons='|'.join(reasons),**diagnostic))
        meals.append(dict(participant_id=str(pid),**meal_responses(group,step,work)))
    feature=pd.DataFrame(features); audit=pd.DataFrame(audits); meal=pd.DataFrame(meals)
    eligible=set(audit.loc[audit.eligible,'participant_id'])
    primary=feature.loc[feature.participant_id.isin(eligible)].reset_index(drop=True)
    require(primary.participant_id.is_unique,'Duplicate participant output')
    require(primary.columns.tolist()==['participant_id']+PRIMARY,'Unexpected primary predictors')
    require(not set(PRIMARY)&FORBIDDEN,'Metadata/target in clustering predictors')
    require(np.isfinite(primary[PRIMARY].to_numpy()).all(),'Missing/nonfinite eligible feature')
    return primary,feature,audit,meal


def select_primary_columns(table):
    correlation=table[PRIMARY].corr()
    retained=[]; dropped=[]
    for feature in REFINEMENT['priority']:
        conflicts=[other for other in retained if abs(correlation.loc[feature,other])>REFINEMENT['absolute_pearson_threshold']]
        if conflicts:
            dropped.append(dict(feature=feature,correlated_with=conflicts,
                correlations={other:float(correlation.loc[feature,other]) for other in conflicts}))
        else: retained.append(feature)
    return [f for f in PRIMARY if f in retained],dropped


def primary_matrix(table,active_features):
    """Explicit identifier-free numeric view for later clustering, never fits."""
    require(bool(active_features) and set(active_features).issubset(PRIMARY),'Unapproved summary predictors')
    require(table.columns.tolist()==['participant_id']+list(active_features),'Unexpected columns in primary participant table')
    require(table.participant_id.is_unique,'Duplicate summary participant')
    matrix=table.loc[:,active_features].copy()
    require(np.isfinite(matrix.to_numpy(dtype=float)).all(),'Missing/nonfinite primary predictor')
    return matrix


def main(source_root):
    source=Path(source_root).resolve(); OUT.mkdir(parents=True,exist_ok=True)
    baseline=pd.read_csv(REPORT/'member4_protected_checksums.csv')
    for r in baseline.itertuples(): require(sha(source/r.source_relative_path)==r.sha256,'Protected source changed')
    cached={p:sha(p) for p in (REPO/'models/member4').glob('*') if p.is_file()}
    reports=[]
    for dataset in ['shanghai','cgmacros']:
        data=load_development(source,dataset)
        primary,all_features,audit,meal=construct(data)
        active,dropped=select_primary_columns(primary)
        primary[PRIMARY].corr().to_csv(OUT/f'{dataset}_candidate_correlations.csv')
        primary=primary[['participant_id']+active]
        primary_matrix(primary,active)
        for label,table in [('primary_features',primary),('all_participant_features',all_features),('coverage_exclusions',audit),('meal_response_screen',meal)]:
            table.to_csv(OUT/f'{dataset}_{label}.local.csv',index=False)
        clinical=data.feature_metadata.loc[data.feature_metadata.feature_group.eq('participant_clinical'),'feature'].tolist()
        descriptions=[]
        for pid,g in data.frame.groupby('participant_id',sort=True):
            for col in clinical:
                values=g[col].dropna(); unique=values.unique()
                # Do not erase within-person clinical inconsistency with a mean.
                descriptions.append(dict(participant_id=str(pid),feature=col,nonmissing_rows=len(values),
                    distinct_values=len(unique),value=str(unique[0]) if len(unique)==1 else '',
                    status='consistent' if len(unique)==1 else ('missing' if len(unique)==0 else 'inconsistent_not_collapsed')))
        pd.DataFrame(descriptions).to_csv(OUT/f'{dataset}_clinical_descriptions.local.csv',index=False)
        eligible_meals=meal.loc[meal.participant_id.isin(primary.participant_id)&meal.valid_events.ge(PLAN['meal_minimum_valid_events_per_participant'])]
        fraction=len(eligible_meals)/len(primary) if len(primary) else 0.
        secondary_ready=fraction>=PLAN['meal_minimum_eligible_participant_fraction'] and len(eligible_meals)>=2
        if secondary_ready:
            primary.merge(eligible_meals[['participant_id']+PLAN['meal_response_features']],on='participant_id',validate='one_to_one').to_csv(OUT/f'{dataset}_secondary_meal_features.local.csv',index=False)
        primary[active].isna().sum().rename_axis('feature').reset_index(name='missing_eligible_participants').to_csv(OUT/f'{dataset}_primary_missingness.csv',index=False)
        reason_counts=audit.loc[~audit.eligible,'exclusion_reasons'].str.split('|').explode().value_counts().to_dict()
        corr=primary[active].corr(); corr.to_csv(OUT/f'{dataset}_primary_correlations.csv')
        coverage_fields=['observed_slot_hours','valid_pair_fraction','paired_dates','input_rows']
        coverage_associations=[]
        combined=primary.merge(audit,on='participant_id')
        for feature in active:
            for coverage in coverage_fields:
                value=combined[feature].corr(combined[coverage],method='spearman') if combined[coverage].nunique()>1 else None
                coverage_associations.append(dict(feature=feature,coverage_variable=coverage,spearman_r=value))
        pd.DataFrame(coverage_associations).to_csv(OUT/f'{dataset}_coverage_associations.csv',index=False)
        reports.append(dict(dataset=dataset,total_development_participants=len(data.development_ids),eligible_participants=len(primary),
            excluded_participants=len(audit)-len(primary),exclusion_reason_counts=reason_counts,
            primary_features=active,dropped_redundant_candidates=dropped,
            locked_rows_filtered_by_loader=data.excluded_rows,valid_change_pairs=int(audit.valid_15min_pairs.fillna(0).sum()),
            gaps_over_twice_nominal=int(audit.gaps_over_twice_nominal.fillna(0).sum()),backwards_steps_sorted=int(audit.backwards_steps_before_sort.sum()),
            observed_slot_hours_range=[float(audit.observed_slot_hours.min()),float(audit.observed_slot_hours.max())],
            paired_dates_range=[int(audit.paired_dates.min()),int(audit.paired_dates.max())],
            stricter_coverage_participants=int(combined.stricter_coverage_eligible.sum()),
            primary_missing_cells=int(primary[active].isna().sum().sum()),
            meal_recorded_events=int(meal.recorded_events.sum()),meal_valid_events=int(meal.valid_events.sum()),
            meal_rejected_overlap=int(meal.rejected_overlap.sum()),meal_rejected_window=int(meal.rejected_window.sum()),
            meal_participants_with_minimum_events=len(eligible_meals),meal_participant_fraction=fraction,secondary_meal_set_created=secondary_ready,
            clinical_inconsistent_participant_feature_pairs=sum(r['status']=='inconsistent_not_collapsed' for r in descriptions)))
    for r in baseline.itertuples(): require(sha(source/r.source_relative_path)==r.sha256,'Protected source changed during run')
    require(all(sha(p)==h for p,h in cached.items()),'Model caches changed')
    evidence=dict(plan=PLAN,plan_sha256=sha(REPORT/'clustering_feature_plan.json'),script_sha256=sha(Path(__file__)),datasets=reports,
        redundancy_refinement=REFINEMENT,refinement_sha256=sha(REPORT/'clustering_redundancy_refinement.json'),
        protected_files=len(baseline),protected_changes=0,cached_files=len(cached),cached_changes=0,
        model_fits=0,clustering_fits=0,predictions=0,locked_test_measurements_analyzed=0)
    (REPORT/'participant_summary_evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--source-root',type=Path,required=True)
    main(parser.parse_args().source_root)
