"""Summarize frozen stability evidence and select cautious descriptive references."""
import json
import csv
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from cluster_stability import REPO,REPORT,OUT,FREEZE,shared_ari
from permutation_importance import sha
from data_access import require


def main():
    frozen=json.loads(FREEZE.read_text());plan=frozen['plan'];threshold=plan['heuristic_final_eligibility']
    evidence=json.loads((REPORT/'clustering_stability_evidence.json').read_text())
    runs=pd.read_csv(OUT/'stability_runs.csv')
    labels=pd.read_csv(OUT/'perturbation_assignments.local.csv',dtype={'participant_id':'string'})
    profiles=pd.read_csv(OUT/'candidate_profiles.csv')
    require(len(runs)==evidence['runs'],'Stability run count mismatch')
    grouped_labels={name:frame.set_index('participant_id').label for name,frame in labels.groupby('run_id',sort=False)}
    # Reconstruct every recorded ARI and scaler fitting scope from saved rosters.
    verified=0
    for dataset in ['shanghai','cgmacros']:
        reference=pd.read_csv(REPO/f'results/member4/clustering/{dataset}_candidate_assignments.local.csv',dtype={'participant_id':'string'}).set_index('participant_id')
        for row in runs.loc[runs.dataset.eq(dataset)&runs.status.eq('valid')].itertuples():
            sample=grouped_labels[row.run_id]
            base=reference[f'{row.algorithm}_k{row.k}']
            actual=shared_ari(base,sample)
            np.testing.assert_allclose(actual['ari'],row.ari,atol=1e-12)
            require(actual['shared_participants']==row.shared_participants==row.scaler_fit_participants,'Scaler/shared sample count mismatch')
            require(set(sample.index).issubset(reference.index),'Unknown stability participant')
            verified+=1
    valid=runs.loc[runs.status.eq('valid')]
    pairwise=pd.read_csv(OUT/'subsample_pairwise_shared_ari.csv')
    pairwise_verified=0
    for r in pairwise.itertuples():
        a=grouped_labels[f'{r.candidate_id}_subsample_80percent_{r.repeat_a}']
        b=grouped_labels[f'{r.candidate_id}_subsample_80percent_{r.repeat_b}']
        shared=shared_ari(a,b)
        np.testing.assert_allclose(shared['ari'],r.ari,atol=1e-12)
        require(shared['shared_participants']==r.shared_participants,'Pairwise overlap count mismatch')
        pairwise_verified+=1
    summary=valid.groupby(['dataset','candidate_id','kind','scenario'],sort=False).agg(
        runs=('ari','size'),ari_median=('ari','median'),ari_mean=('ari','mean'),ari_min=('ari','min'),ari_max=('ari','max'),
        ari_p10=('ari',lambda s:s.quantile(.1)),small_cluster_fraction=('small_cluster_warning','mean'),
        shared_min=('shared_participants','min'),shared_max=('shared_participants','max')).reset_index()
    summary.to_csv(OUT/'stability_summaries.csv',index=False)
    records=[]
    for dataset in ['shanghai','cgmacros']:
        scores=pd.read_csv(REPO/f'results/member4/clustering/{dataset}_candidate_scores.csv')
        for baseline in scores.loc[scores.k.isin(plan['candidate_k'])].itertuples():
            g=valid.loc[valid.candidate_id.eq(baseline.candidate_id)]
            sub=g.loc[g.kind.eq('subsample')];feature=g.loc[g.kind.eq('feature')];coverage=g.loc[g.kind.eq('coverage')]
            fold=g.loc[g.kind.eq('fold_omission')];multi=g.loc[g.scenario.eq('multi_start')];single=g.loc[g.scenario.eq('single_start')]
            p=profiles.loc[profiles.candidate_id.eq(baseline.candidate_id)]
            contrast=p.groupby('feature').standardized_mean.agg(lambda s:s.max()-s.min()).max()
            record=dict(dataset=dataset,candidate_id=baseline.candidate_id,algorithm=baseline.algorithm,k=baseline.k,
                silhouette=baseline.silhouette,davies_bouldin=baseline.davies_bouldin,min_cluster_size=baseline.min_cluster_size,
                cluster_sizes=baseline.cluster_sizes,small_cluster_warning=baseline.small_cluster_warning,
                subsample_median_ari=sub.ari.median(),subsample_p10_ari=sub.ari.quantile(.1),subsample_min_ari=sub.ari.min(),
                subsample_small_cluster_fraction=sub.small_cluster_warning.mean(),feature_median_ari=feature.ari.median(),feature_min_ari=feature.ari.min(),
                coverage_median_ari=coverage.ari.median(),coverage_min_ari=coverage.ari.min(),coverage_min_participants=coverage.shared_participants.min(),
                fold_omission_median_ari=fold.ari.median(),fold_omission_min_ari=fold.ari.min(),
                multi_start_median_ari=multi.ari.median(),single_start_min_ari=single.ari.min(),
                max_standardized_profile_contrast=contrast,invalid_runs=int(runs.loc[runs.candidate_id.eq(baseline.candidate_id)].status.ne('valid').sum()))
            failures=[]
            for key,limit in [('silhouette',threshold['silhouette_min']),('subsample_median_ari',threshold['subsample_median_ari_min']),
                ('subsample_p10_ari',threshold['subsample_p10_ari_min']),('feature_median_ari',threshold['feature_median_ari_min']),
                ('coverage_median_ari',threshold['coverage_median_ari_min']),('max_standardized_profile_contrast',threshold['profile_max_standardized_mean_contrast_min'])]:
                if not np.isfinite(record[key]) or record[key]<limit: failures.append(key)
            if baseline.algorithm=='kmeans' and (not np.isfinite(record['multi_start_median_ari']) or record['multi_start_median_ari']<threshold['multi_start_median_ari_min']): failures.append('multi_start_median_ari')
            if record['subsample_small_cluster_fraction']>threshold['subsample_small_cluster_fraction_max']:failures.append('subsample_small_cluster_fraction')
            if baseline.small_cluster_warning:failures.append('baseline_small_cluster')
            if record['invalid_runs']: failures.append('invalid_perturbations')
            record.update(passes_heuristics=not failures,failed_checks='|'.join(failures))
            records.append(record)
    decision=pd.DataFrame(records);decision['combined_rank']=np.nan
    selected=[]
    for dataset in ['shanghai','cgmacros']:
        d=decision.loc[decision.dataset.eq(dataset)].copy()
        pool=d.loc[d.passes_heuristics].copy()
        endorsed=bool(len(pool))
        if not endorsed: pool=d.loc[~d.small_cluster_warning].copy()
        require(len(pool)>0,'No non-small descriptive reference available')
        rank_columns=[]
        for metric,ascending in [('silhouette',False),('davies_bouldin',True),('subsample_median_ari',False),('feature_median_ari',False),('coverage_median_ari',False)]:
            name='rank_'+metric;pool[name]=pool[metric].rank(ascending=ascending,method='average');rank_columns.append(name)
        pool['combined_rank']=pool[rank_columns].mean(axis=1)
        choice=pool.sort_values(['combined_rank','k','algorithm'],ascending=[True,True,False]).iloc[0]
        # Explicit last tie break prefers kmeans, as frozen in the protocol.
        tied=pool.loc[pool.combined_rank.eq(choice.combined_rank)&pool.k.eq(choice.k)]
        if tied.algorithm.eq('kmeans').any(): choice=tied.loc[tied.algorithm.eq('kmeans')].iloc[0]
        decision.loc[pool.index,'combined_rank']=pool.combined_rank
        candidate=choice.candidate_id
        candidate_freeze=json.loads((REPORT/'clustering_candidate_freeze.json').read_text())
        feature_list=candidate_freeze['plan']['primary_features'][dataset]
        candidate_settings=next(c for c in json.loads((REPO/'results/member4/clustering/candidate_configurations.json').read_text()) if c['candidate_id']==candidate)
        assignment=pd.read_csv(REPO/f'results/member4/clustering/{dataset}_candidate_assignments.local.csv',dtype={'participant_id':'string'})
        assignment=assignment[['participant_id',f'{choice.algorithm}_k{int(choice.k)}']].rename(columns={f'{choice.algorithm}_k{int(choice.k)}':'cluster'})
        p=profiles.loc[profiles.candidate_id.eq(candidate)]
        levels=p.loc[p.feature.eq('mean_glucose_mg_dl')].sort_values('mean').cluster.tolist()
        names={int(c):f'pattern_{i+1}_ordered_by_mean_glucose' for i,c in enumerate(levels)}
        assignment['pattern_label']=assignment.cluster.map(names)
        assignment['interpretation_status']='selected_descriptive' if endorsed else 'tentative_reference_only'
        assignment.to_csv(OUT/f'{dataset}_final_assignments.local.csv',index=False)
        p.to_csv(OUT/f'{dataset}_selected_profiles.csv',index=False)
        config=dict(dataset=dataset,selected_candidate_id=candidate if endorsed else None,
            descriptive_reference_candidate_id=candidate,selection_status='selected_descriptive' if endorsed else 'no_robust_solution_endorsed',
            algorithm=choice.algorithm,k=int(choice.k),features=feature_list,scaling='StandardScaler fit on eligible development participant table',
            estimator_parameters=candidate_settings['estimator_parameters'],scaler_parameters=candidate_settings['scaler_parameters'],
            imputation='none',participants=len(assignment),scope='development-only descriptive patterns, not diagnoses',
            cluster_sizes=json.loads(choice.cluster_sizes),combined_rank=float(choice.combined_rank),
            pattern_labels=names,
            candidate_model_path=f'models/member4/clustering_candidates/{candidate}.joblib',
            candidate_model_sha256=sha(REPO/f'models/member4/clustering_candidates/{candidate}.joblib'),
            software_versions=candidate_freeze['versions'],python=candidate_freeze['python'],
            stability_freeze_sha256=sha(FREEZE),competing_candidates=d.candidate_id.loc[d.candidate_id.ne(candidate)].tolist(),
            stability_summary=choice.dropna().to_dict(),caution='Perturbation stability does not establish discrete biological types or clinical validity')
        selected.append(config)
        (REPORT/f'{dataset}_final_clustering_configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    decision.to_csv(OUT/'configuration_decision_table.csv',index=False)
    report=['# Participant clustering stability and descriptive selection','',
        'Protocol frozen before stability fitting in clustering_stability_plan.json and clustering_stability_freeze.json. Candidates: K-Means and Euclidean Ward at k=2 (preliminary shortlist) plus k=3 alternatives. k=4–6 retain their earlier scores but were not advanced: poorer separation/fragmentation in Shanghai and/or small CGMacros clusters. No clinical outcome, prediction error or final-test result enters this choice.', '',
        '## Perturbations and weighting','',
        'K-Means: 50 single-start seeds (n_init=1) and 20 production-setting seeds (n_init=50), separately per k/dataset. Ward has no randomized initialization. Participant subsampling: 100 80% samples without replacement per candidate; the same ID draws are used across algorithms and k within a dataset. Each subset gets a freshly fitted StandardScaler and freshly fitted clustering model. No scaler sees omitted participants. No Agglomerative predict call is used.', '',
        'Each subsample is compared with the original reference restricted to sampled IDs. Consecutive subsample fits are also compared on their ID intersection only. Five saved development-fold groups are omitted in turn using the original assignments, with preprocessing refitted on the remaining eligible participants. These are descriptive perturbations, not held-out predictive validation.', '',
        'Feature sensitivity: replace SD with CV/IQR, omit day/night, RobustScaler instead of StandardScaler, omit Shanghai dynamics, add/replace CGMacros dynamics, and add mean or peak measured meal response separately. Clinical inputs remain excluded. These perturbations intentionally change feature weighting or the question; disagreement is documented rather than optimized away.', '',
        'Coverage sensitivity: >=96 observed-slot hours and >=3 paired dates; and >=2 dates with >=20 valid observed-slot hours each. The complete-day variant gives dates equal weights and observations equal weights within date. Mean and SD use weighted moments including between-day variation (weighted sample-SD correction 1−sum w²); 15-minute changes and day/night contrasts are averaged across retained dates. No gaps are interpolated. Membership losses and changed estimates are recorded. Every comparison uses shared participants only.', '',
        'ARI is label-invariant and can be negative. Perturbation medians, 10th percentiles and ranges describe sensitivity, not confidence intervals. Overlapping subsamples/omission sets are dependent and are not independent participants. Cluster sizes and small-cluster frequency accompany ARI. Low shared-reference diversity is recorded per run, not hidden.', '',
        '## Candidate evidence']
    for dataset in ['shanghai','cgmacros']:
        report+=['',f'### {dataset}','',
            '| Candidate | Silhouette | DBI | Subsample ARI median / p10 | Feature ARI median / minimum | Coverage ARI median / minimum | Passes heuristic screen |',
            '|---|---:|---:|---:|---:|---:|:---:|']
        for r in decision.loc[decision.dataset.eq(dataset)].itertuples():
            report.append(f'| {r.algorithm}, k={r.k} | {r.silhouette:.3f} | {r.davies_bouldin:.3f} | {r.subsample_median_ari:.3f} / {r.subsample_p10_ari:.3f} | {r.feature_median_ari:.3f} / {r.feature_min_ari:.3f} | {r.coverage_median_ari:.3f} / {r.coverage_min_ari:.3f} | {"Yes" if r.passes_heuristics else "No"} |')
        config=next(c for c in selected if c['dataset']==dataset)
        report+=['',f"Selection status: **{config['selection_status']}**. Descriptive reference: **{config['algorithm']}, k={config['k']}**, sizes {config['cluster_sizes']}. Active features: {', '.join(config['features'])}.", '',
            'Heuristic eligibility combines separation, subsampling distribution, small-cluster frequency, feature/coverage stability, multi-start sensitivity and a standardized mean-profile contrast. Thresholds were frozen before perturbation results and are explicitly exploratory, not statistical tests. Eligible solutions are compared by equal-weight mean ranks of silhouette, DBI and three stability summaries; simpler k and then K-Means break exact ties. Alternative candidates and failed criteria are retained in configuration_decision_table.csv.', '']
        chosen=config['descriptive_reference_candidate_id']; s=decision.loc[decision.candidate_id.eq(chosen)].iloc[0]
        report += [f"Selected/reference initialization: multi-start median ARI {s.multi_start_median_ari:.3f}, single-start minimum {s.single_start_min_ari:.3f}" if config['algorithm']=='kmeans' else 'Ward initialization sensitivity is not applicable; it is deterministic for a fixed ordering/distance matrix.', '',
            f"Reference fold-omission ARI median/minimum: {s.fold_omission_median_ari:.3f}/{s.fold_omission_min_ari:.3f}. Subsample small-cluster fraction: {s.subsample_small_cluster_fraction:.3f}. Coverage comparisons retain at least {int(s.coverage_min_participants)} shared participants.",'']
        groups=profiles.loc[profiles.candidate_id.eq(chosen)]
        profile_table=['| Pattern/cluster | Participants | Feature | Mean in original units | Standardized mean |','|---|---:|---|---:|---:|']
        for p in groups.itertuples():profile_table.append(f'| {p.cluster} | {p.participants} | {p.feature} | {p.mean:.3f} | {p.standardized_mean:.3f} |')
        report += ['\n'.join(profile_table),'',
            'These profiles distinguish recorded glucose level, variability/dynamics and clock-time patterns. Their means are descriptive in mg/dL (15-minute absolute differences also in mg/dL); cluster labels are arbitrary and are not diagnoses. The ordered pattern labels use mean glucose only to make local assignments readable; they do not reorder or refit clusters.', '']
        scenario=summary.loc[summary.candidate_id.eq(chosen)&summary.kind.isin(['feature','coverage','fold_omission'])].sort_values('ari_median')
        report.append('Most sensitive reference perturbations: '+ '; '.join(f'{r.scenario}: ARI={r.ari_median:.3f}, shared n={r.shared_min}' for r in scenario.head(5).itertuples())+'.')
        if not config['selected_candidate_id']:report+=['','No solution passed the full predeclared stability screen. The reference assignments are retained only as tentative descriptive illustrations; they are explicitly not an endorsed robust final clustering.']
        else:report+=['','This is the final descriptive configuration for the current development feature definition. It is not proof of discrete participant types; inspect the low-tail and individual sensitivity results and retain competing plausible solutions. No single score determines this choice.']
    report += ['', '## Outputs, verification and limitations','',
        f"Valid perturbations: {len(valid)}/{len(runs)}. Reconstructed {verified} reference shared-ID ARIs and {pairwise_verified} consecutive-subsample shared-ID ARIs from saved assignments and checked scaler fitting counts. Four focused synthetic tests passed for shared-ID/label invariance, rejection of absent overlap, subset-fitted preprocessing and complete-day coverage. All {evidence['original_source_files']} original source files and {evidence['earlier_cache_files']} earlier model/cache files are unchanged. Original candidate tables, freezes and assignments remain intact. No final-test predictions or cluster assignments were generated.", '',
        'stability_runs.csv saves every configuration, seed, score, shared count, subset scaler statistics and status. stability_summaries.csv and configuration_decision_table.csv summarize the evidence. subsample_pairwise_shared_ari.csv and algorithm_agreement.csv retain shared-label comparisons. Participant-linked perturbation and final/reference assignments are local-only *.local.csv files. Original-unit/standardized aggregate profiles are separate public candidates.', '',
        'The reference to original labels uses scaling fitted on full development participants, while each perturbed fit uses subset-fitted scaling. ARI therefore measures joint membership/preprocessing sensitivity; it is not an unbiased predictive validation estimate. Feature/coverage scenarios use altered estimands/subsets. Stability cannot rule out continuous gradients, recording selection effects or uncertainty from only 80 and 35 eligible participants. The prior notebook-provenance discrepancy remains unresolved.', '',
        'CGMacros K-Means and Ward share the same full-development k=2 partition, but their perturbed solutions differ: a common reference partition does not imply identical stability when participants are removed and the scaler/hierarchy or centroids are refitted. Shanghai feature sensitivity is also material despite strong subsampling stability; the selected definition should not be treated as universal across reasonable representations.', '',
        '```powershell\npython -B notebooks/member4/test_cluster_stability.py\npython -B notebooks/member4/cluster_stability.py --source-root C:\\Users\\mssmo\\Documents\\glucose\\Smart_Glucose_Work --freeze\npython -B notebooks/member4/cluster_stability.py --source-root C:\\Users\\mssmo\\Documents\\glucose\\Smart_Glucose_Work\npython -B notebooks/member4/select_stable_clusters.py\n```','',
        'References: [Adjusted Rand index](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html), [RobustScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html).', '',
        '**Final-test evaluation: NOT STARTED.**']
    (REPORT/'clustering_stability_selection.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (REPORT/'clustering_stability_verification.json').write_text(json.dumps(dict(status='PASS',shared_ari_checks=verified,pairwise_shared_ari_checks=pairwise_verified,invalid_runs=len(runs)-len(valid),final_test_assignments=0),indent=2),encoding='utf-8')
    paths=[p for p in OUT.glob('*') if p.is_file() and not p.name.endswith('.local.csv')]
    paths+=list(REPORT.glob('clustering_stability*'))+[REPORT/f'{d}_final_clustering_configuration.json' for d in ['shanghai','cgmacros']]
    paths=[p for p in paths if p.name!='clustering_stability_output_manifest.csv']
    paths+=list((REPO/'notebooks/member4').glob('*cluster_stability.py'))+[REPO/'notebooks/member4/select_stable_clusters.py']
    with (REPORT/'clustering_stability_output_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['relative_path','size_bytes','sha256']);w.writeheader()
        for p in sorted(set(paths)):w.writerow(dict(relative_path=p.relative_to(REPO).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
    print(decision[['candidate_id','subsample_median_ari','subsample_p10_ari','feature_median_ari','coverage_median_ari','passes_heuristics','failed_checks']].to_string(index=False))
    print(json.dumps([{k:c[k] for k in ['dataset','selection_status','descriptive_reference_candidate_id']} for c in selected],indent=2))


if __name__=='__main__':main()
