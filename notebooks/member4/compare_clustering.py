"""Freeze and score descriptive participant clusters; no glucose-row loading."""
import argparse
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score,davies_bouldin_score
from threadpoolctl import threadpool_limits
from participant_summaries import primary_matrix,OUT as INPUT,REPORT,REPO
from data_access import require
from permutation_importance import sha,json_sha

OUT=REPO/'results/member4/clustering'
PLAN_PATH=REPORT/'clustering_candidate_plan.json'
FREEZE_PATH=REPORT/'clustering_candidate_freeze.json'


def load_participants(source,dataset,plan):
    table=pd.read_csv(INPUT/f'{dataset}_primary_features.local.csv',dtype={'participant_id':'string'})
    coverage=pd.read_csv(INPUT/f'{dataset}_coverage_exclusions.local.csv',dtype={'participant_id':'string'})
    assignments=pd.read_csv(source/f'reports/modeling/{dataset}_development_folds.csv',dtype={'participant_id':'string'})
    split=pd.read_csv(source/f'reports/modeling/{dataset}_split.csv',dtype={'participant_id':'string'})
    dev=set(split.loc[split.dataset_split.eq('development'),'participant_id'])
    test=set(split.loc[split.dataset_split.eq('test'),'participant_id'])
    require(len(dev)==(80 if dataset=='shanghai' else 36),'Unexpected development roster')
    require(coverage.participant_id.is_unique and set(coverage.participant_id)==dev,'Coverage roster mismatch')
    require(assignments.participant_id.is_unique and set(assignments.participant_id)==dev and set(assignments.validation_fold)==set(range(1,6)),'Predictive fold assignments invalid')
    require(set(table.participant_id)==set(coverage.loc[coverage.eligible,'participant_id']),'Eligible participant selection changed')
    require(set(table.participant_id).issubset(dev) and set(table.participant_id).isdisjoint(test),'Non-development clustering participant')
    require(len(table)==plan['expected_participants'][dataset],'Unexpected eligible participant count')
    evidence=json.loads((REPORT/'participant_summary_evidence.json').read_text())
    recorded=next(r['primary_features'] for r in evidence['datasets'] if r['dataset']==dataset)
    require(recorded==plan['primary_features'][dataset],'Frozen feature list differs from construction evidence')
    X=primary_matrix(table,recorded)
    require(X.nunique().gt(1).all(),'Constant feature: review before freezing')
    return table,X


def input_paths(source):
    paths=[PLAN_PATH,REPORT/'participant_summary_evidence.json',REPORT/'clustering_feature_plan.json',REPORT/'clustering_redundancy_refinement.json',Path(__file__)]
    for d in ['shanghai','cgmacros']:
        paths += [INPUT/f'{d}_primary_features.local.csv',INPUT/f'{d}_coverage_exclusions.local.csv',
            source/f'reports/modeling/{d}_split.csv',source/f'reports/modeling/{d}_development_folds.csv']
    return paths


def freeze(source):
    plan=json.loads(PLAN_PATH.read_text())
    for d in ['shanghai','cgmacros']: load_participants(source,d,plan)
    paths=input_paths(source)
    hashes={str(p.resolve()):sha(p) for p in paths}
    record=dict(plan=plan,input_sha256=hashes,versions={p:importlib.metadata.version(p) for p in ['scikit-learn','numpy','pandas','joblib']},
        python=platform.python_version(),fits_performed=0)
    if FREEZE_PATH.exists(): require(json.loads(FREEZE_PATH.read_text())==record,'Freeze differs; do not overwrite after inspecting scores')
    else: FREEZE_PATH.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('Frozen input hashes, feature order and settings. Fits performed: 0')


def score_candidate(Z,labels,requested_k):
    unique,counts=np.unique(labels,return_counts=True)
    require(len(unique)==requested_k and 1<len(unique)<len(Z),'Candidate lacks requested distinct clusters')
    return dict(silhouette=float(silhouette_score(Z,labels,metric='euclidean')),
        davies_bouldin=float(davies_bouldin_score(Z,labels)),
        cluster_sizes=json.dumps({str(int(label)):int(count) for label,count in zip(unique,counts)},sort_keys=True),
        min_cluster_size=int(counts.min()),max_cluster_size=int(counts.max()),
        actual_clusters=len(unique))


def pareto_frontier(table):
    indices=[]
    for index,row in table.iterrows():
        dominates=(table.silhouette.ge(row.silhouette)&table.davies_bouldin.le(row.davies_bouldin)&
            (table.silhouette.gt(row.silhouette)|table.davies_bouldin.lt(row.davies_bouldin)))
        if not dominates.any(): indices.append(index)
    return indices


def run(source):
    require(FREEZE_PATH.exists(),'Freeze inputs/settings before fitting')
    frozen=json.loads(FREEZE_PATH.read_text()); plan=frozen['plan']
    require(plan==json.loads(PLAN_PATH.read_text()),'Plan changed after freeze')
    for path,h in frozen['input_sha256'].items(): require(sha(path)==h,'Frozen input changed: '+path)
    protected=pd.read_csv(REPORT/'member4_protected_checksums.csv')
    for row in protected.itertuples(): require(sha(source/row.source_relative_path)==row.sha256,'Protected source changed')
    old_cache={p:sha(p) for p in (REPO/'models/member4').rglob('*') if p.is_file()}
    OUT.mkdir(parents=True,exist_ok=True); cache=REPO/'models/member4/clustering_candidates'; cache.mkdir(parents=True,exist_ok=True)
    records=[]; configs=[]; scalers=[]
    with threadpool_limits(limits=1):
        for dataset in ['shanghai','cgmacros']:
            table,X=load_participants(source,dataset,plan)
            scaler=StandardScaler(with_mean=True,with_std=True); Z=scaler.fit_transform(X)
            np.testing.assert_allclose(Z.mean(axis=0),0,atol=1e-12)
            np.testing.assert_allclose(Z.std(axis=0,ddof=0),1,atol=1e-12)
            pd.DataFrame(Z,columns=X.columns).assign(participant_id=table.participant_id).to_csv(OUT/f'{dataset}_standardized_inputs.local.csv',index=False)
            for j,feature in enumerate(X.columns): scalers.append(dict(dataset=dataset,feature=feature,mean=float(scaler.mean_[j]),scale=float(scaler.scale_[j]),variance=float(scaler.var_[j]),participants=len(X),scope='all_eligible_development_descriptive'))
            assignments=table[['participant_id']].copy()
            for algorithm in ['kmeans','agglomerative_ward']:
                for k in plan['candidate_k']:
                    started=time.perf_counter(); key=f'{dataset}_{algorithm}_k{k}'
                    model=KMeans(n_clusters=k,**plan['kmeans']) if algorithm=='kmeans' else AgglomerativeClustering(n_clusters=k,**plan['agglomerative'])
                    config=dict(candidate_id=key,dataset=dataset,algorithm=algorithm,k=k,features=list(X.columns),
                        estimator_parameters=model.get_params(),scaler_parameters=scaler.get_params(),imputation='none',
                        eligible_participants=len(table),freeze_sha256=sha(FREEZE_PATH),scope=plan['scope'])
                    configs.append(config)
                    record=dict(candidate_id=key,dataset=dataset,algorithm=algorithm,k=k,participants=len(table),features=len(X.columns))
                    try:
                        labels=model.fit_predict(Z)
                        scores=score_candidate(Z,labels,k)
                        threshold=max(3,math.ceil(.05*len(X)))
                        require(threshold==plan['small_cluster_thresholds'][dataset],'Warning threshold differs from plan')
                        record.update(scores,status='valid',error='',small_cluster_threshold=threshold,
                            small_cluster_warning=scores['min_cluster_size']<threshold,
                            imbalance_warning=scores['max_cluster_size']/len(X)>.9,
                            weak_separation_flag=scores['silhouette']<.25,
                            inertia=float(model.inertia_) if algorithm=='kmeans' else None,
                            iterations=int(model.n_iter_) if algorithm=='kmeans' else None)
                        assignments[f'{algorithm}_k{k}']=labels
                        joblib.dump(dict(scaler=scaler,estimator=model,features=list(X.columns),
                            roster_sha256=json_sha(sorted(table.participant_id)),config=config),cache/f'{key}.joblib')
                    except Exception as exc:
                        record.update(status='invalid',error=f'{type(exc).__name__}: {exc}')
                    record['elapsed_seconds']=time.perf_counter()-started
                    records.append(record)
            assignments.to_csv(OUT/f'{dataset}_candidate_assignments.local.csv',index=False)
    results=pd.DataFrame(records); results['pareto_without_size_warning']=False; results['preliminary_review_anchor']=False
    for dataset in ['shanghai','cgmacros']:
        valid=results.loc[results.dataset.eq(dataset)&results.status.eq('valid')&~results.small_cluster_warning.fillna(True)&~results.imbalance_warning.fillna(True)]
        frontier=pareto_frontier(valid)
        results.loc[frontier,'pareto_without_size_warning']=True
        if frontier:
            simplest=results.loc[frontier,'k'].min()
            # Preserve algorithm alternatives at the simplest frontier k.
            results.loc[results.index.isin(frontier)&results.k.eq(simplest),'preliminary_review_anchor']=True
    for dataset in ['shanghai','cgmacros']:
        results.loc[results.dataset.eq(dataset)].to_csv(OUT/f'{dataset}_candidate_scores.csv',index=False)
    pd.DataFrame(scalers).to_csv(OUT/'scaling_parameters.csv',index=False)
    (OUT/'candidate_configurations.json').write_text(json.dumps(configs,indent=2),encoding='utf-8')
    for row in protected.itertuples(): require(sha(source/row.source_relative_path)==row.sha256,'Protected source changed during fit')
    for p,h in old_cache.items(): require(sha(p)==h,'Earlier cached model changed')
    for path,h in frozen['input_sha256'].items(): require(sha(path)==h,'Frozen input changed during fit')
    evidence=dict(freeze_sha256=sha(FREEZE_PATH),candidate_fits_attempted=len(records),valid_candidates=int(results.status.eq('valid').sum()),
        protected_files=len(protected),protected_changes=0,earlier_cached_files=len(old_cache),earlier_cached_changes=0,
        predictive_folds_changed=False,random_row_splits_created=0,locked_participants_used=0,final_test_predictions=0,
        stability_assessed=False,final_configuration_selected=False,
        new_cache_sha256={p.name:sha(p) for p in cache.glob('*.joblib')})
    (REPORT/'clustering_candidate_evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(results[['dataset','algorithm','k','silhouette','davies_bouldin','min_cluster_size','small_cluster_warning','pareto_without_size_warning','preliminary_review_anchor']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--source-root',required=True,type=Path)
    parser.add_argument('--freeze',action='store_true'); args=parser.parse_args()
    (freeze if args.freeze else run)(args.source_root.resolve())
