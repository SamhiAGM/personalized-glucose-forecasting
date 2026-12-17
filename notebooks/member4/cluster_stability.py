"""Development participant clustering perturbations; never predicts unseen IDs."""
import argparse
import json
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.preprocessing import StandardScaler,RobustScaler
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from data_access import load_development,require
from participant_summaries import glucose_profile,PRIMARY,OUT as FEATURES,REPO,REPORT
from compare_clustering import load_participants,score_candidate
from permutation_importance import sha,seed_for

OUT=REPO/'results/member4/clustering_stability'
PLAN_PATH=REPORT/'clustering_stability_plan.json'
FREEZE=REPORT/'clustering_stability_freeze.json'


def shared_ari(a,b):
    require(a.index.is_unique and b.index.is_unique,'Duplicate participant labels')
    shared=a.index.intersection(b.index).sort_values()
    require(len(shared)>=2,'Too few shared participants for ARI')
    return dict(ari=float(adjusted_rand_score(a.loc[shared],b.loc[shared])),shared_participants=len(shared),
        reference_clusters_shared=int(a.loc[shared].nunique()),comparison_clusters_shared=int(b.loc[shared].nunique()))


def fitted_partition(X,algorithm,k,seed=42,n_init=50,scaling='standard'):
    require(X.index.is_unique and len(X)>k and np.isfinite(X.to_numpy()).all(),'Invalid participant matrix')
    require(X.nunique().gt(1).all(),'Constant feature in subset')
    scaler=RobustScaler() if scaling=='robust' else StandardScaler()
    Z=scaler.fit_transform(X)
    model=KMeans(n_clusters=k,init='k-means++',n_init=n_init,random_state=seed,max_iter=300,tol=1e-4,algorithm='lloyd') if algorithm=='kmeans' else AgglomerativeClustering(n_clusters=k,linkage='ward',metric='euclidean',compute_full_tree=True)
    labels=model.fit_predict(Z)
    stats=score_candidate(Z,labels,k)
    stats.update(small_cluster_warning=stats['min_cluster_size']<max(3,math.ceil(.05*len(X))),
        inertia=float(model.inertia_) if algorithm=='kmeans' else None,scaler_fit_participants=len(X),
        scaler_refitted_on_current_subset=True,scaling=scaling,features='|'.join(X.columns),
        scaler_center=json.dumps((scaler.center_ if scaling=='robust' else scaler.mean_).tolist()),
        scaler_scale=json.dumps(scaler.scale_.tolist()))
    return pd.Series(labels,index=X.index),stats,scaler,model


def complete_day_profiles(data,eligible):
    rows=[]; step=15 if data.dataset=='shanghai' else 1
    frame=data.frame.loc[data.frame.participant_id.isin(eligible),['participant_id','timestamp','current_glucose','meal_event_at_t']].copy()
    for pid,g in frame.groupby('participant_id',sort=True):
        g=g.copy();g['date']=pd.to_datetime(g.timestamp).dt.date
        days=[];means=[];moments=[];sum_w2=[]
        for _,day in g.groupby('date'):
            valid=pd.to_numeric(day.current_glucose,errors='coerce')
            valid=valid.loc[np.isfinite(valid)&valid.gt(0)]
            if len(valid)*step/60<20: continue
            features,_,_,_=glucose_profile(day,step)
            if not np.isfinite(list(features.values())).all(): continue
            days.append(features);means.append(valid.mean());moments.append((valid**2).mean());sum_w2.append(1/len(valid))
        if len(days)<2: continue
        mean=float(np.mean(means)); variance=max(0.,float(np.mean(moments))-mean**2)
        # Weights 1/(D*n_date) give equal date weights; weighted sample-SD correction.
        sd=np.sqrt(variance/(1-np.mean(sum_w2)/len(days)))
        row={f:float(np.mean([d[f] for d in days])) for f in PRIMARY}
        row.update(mean_glucose_mg_dl=mean,sd_glucose_mg_dl=float(sd),participant_id=str(pid),complete_dates=len(days))
        rows.append(row)
    require(bool(rows),'No participants meet complete-day coverage')
    return pd.DataFrame(rows).set_index('participant_id')


def variants(data,base):
    d=data.dataset
    audit=pd.read_csv(FEATURES/f'{d}_coverage_exclusions.local.csv',dtype={'participant_id':'string'}).set_index('participant_id')
    candidates=pd.read_csv(FEATURES/f'{d}_all_participant_features.local.csv',dtype={'participant_id':'string'}).set_index('participant_id')
    variants={}
    for name,column in [('replace_sd_with_cv','cv_glucose_percent'),('replace_sd_with_iqr','iqr_glucose_mg_dl')]:
        matrix=base.drop(columns='sd_glucose_mg_dl').copy();matrix[column]=audit.loc[base.index,column]
        variants[name]=(matrix,'feature','standard')
    variants['omit_day_night']=(base.drop(columns='day_minus_night_glucose_mg_dl'),'feature','standard')
    variants['robust_scaling']=(base.copy(),'feature','robust')
    if d=='shanghai': variants['omit_dynamics']=(base.drop(columns='mean_absolute_change_15min_mg_dl'),'feature','standard')
    else:
        matrix=base.copy();matrix['mean_absolute_change_15min_mg_dl']=candidates.loc[base.index,'mean_absolute_change_15min_mg_dl']
        variants['add_dynamics']=(matrix,'feature','standard')
        variants['replace_sd_with_dynamics']=(matrix.drop(columns='sd_glucose_mg_dl'),'feature','standard')
    strict=base.loc[audit.loc[base.index,'stricter_coverage_eligible']]
    variants['strict_96hours_3paired_dates']=(strict,'coverage','standard')
    complete=complete_day_profiles(data,set(base.index))
    variants['complete_days_equal_weight']=(complete.loc[:,base.columns],'coverage','standard')
    complete.to_csv(OUT/f'{d}_complete_day_profiles.local.csv')
    meal_path=FEATURES/f'{d}_secondary_meal_features.local.csv'
    if meal_path.exists():
        meal=pd.read_csv(meal_path,dtype={'participant_id':'string'}).set_index('participant_id')
        for name,feature in [('add_mean_meal_response','meal_mean_increment_0_120_mg_dl'),('add_peak_meal_response','meal_peak_increment_0_120_mg_dl')]:
            matrix=base.loc[base.index.intersection(meal.index)].copy();matrix[feature]=meal.loc[matrix.index,feature]
            variants[name]=(matrix,'feature','standard')
    return variants


def inputs(source):
    files=[PLAN_PATH,Path(__file__),REPORT/'clustering_candidate_freeze.json',REPORT/'participant_summary_evidence.json']
    files += list(FEATURES.glob('*.local.csv'))
    files += list((REPO/'results/member4/clustering').glob('*.local.csv'))
    files += list((REPO/'results/member4/clustering').glob('*candidate_scores.csv'))
    for d in ['shanghai','cgmacros']:
        files += [source/f'data/processed/{d}_ml_ready.csv',source/f'reports/modeling/{d}_split.csv',source/f'reports/modeling/{d}_development_folds.csv']
    return {str(p.resolve()):sha(p) for p in files}


def freeze(source):
    record=dict(plan=json.loads(PLAN_PATH.read_text()),input_sha256=inputs(source),fits_performed=0)
    if FREEZE.exists(): require(json.loads(FREEZE.read_text())==record,'Existing stability freeze differs; do not overwrite')
    else: FREEZE.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('Stability protocol and inputs frozen before fitting.')


def run(source):
    frozen=json.loads(FREEZE.read_text());plan=frozen['plan']
    require(inputs(source)==frozen['input_sha256'],'Frozen stability inputs changed')
    old={p:sha(p) for folder in ['models','reports','results','notebooks','data/processed'] for p in (source/folder).rglob('*') if p.is_file()}
    cache={p:sha(p) for p in (REPO/'models/member4').rglob('*') if p.is_file()}
    OUT.mkdir(parents=True,exist_ok=True)
    candidate_plan=json.loads((REPORT/'clustering_candidate_plan.json').read_text())
    records=[];local=[];pairwise=[];agreement=[];profiles=[]
    with threadpool_limits(limits=1):
        for dataset in ['shanghai','cgmacros']:
            print(dataset+': preparing development-only sensitivities',flush=True)
            data=load_development(source,dataset)
            table,X=load_participants(source,dataset,candidate_plan)
            X.index=table.participant_id;X.index.name='participant_id'
            scenarios=variants(data,X)
            old_assign=pd.read_csv(REPO/f'results/member4/clustering/{dataset}_candidate_assignments.local.csv',dtype={'participant_id':'string'}).set_index('participant_id')
            fits={}
            for algorithm in plan['algorithms']:
                for k in plan['candidate_k']:
                    candidate=f'{dataset}_{algorithm}_k{k}'; reference=old_assign[f'{algorithm}_k{k}']
                    baseline_model=joblib.load(REPO/f'models/member4/clustering_candidates/{candidate}.joblib')
                    np.testing.assert_array_equal(reference.loc[X.index],baseline_model['estimator'].labels_)
                    Z=baseline_model['scaler'].transform(X)
                    for label in sorted(reference.unique()):
                        ids=reference.index[reference.eq(label)]
                        for j,feature in enumerate(X.columns):
                            values=X.loc[ids,feature]
                            profiles.append(dict(dataset=dataset,candidate_id=candidate,cluster=int(label),feature=feature,participants=len(ids),
                                mean=float(values.mean()),median=float(values.median()),sd=float(values.std()),
                                standardized_mean=float(Z[X.index.isin(ids),j].mean())))
                    def evaluate(name,matrix,kind,repeat=0,seed=42,n_init=50,scaling='standard'):
                        run_id=f'{candidate}_{kind}_{name}_{repeat}'
                        try:
                            labels,stats,_,_=fitted_partition(matrix,algorithm,k,seed,n_init,scaling)
                            compared=shared_ari(reference,labels)
                            record=dict(dataset=dataset,candidate_id=candidate,algorithm=algorithm,k=k,kind=kind,scenario=name,
                                repeat=repeat,seed=seed,n_init=n_init if algorithm=='kmeans' else None,status='valid',error='',
                                run_id=run_id,**stats,**compared)
                            for pid,label in labels.items(): local.append(dict(run_id=run_id,candidate_id=candidate,participant_id=pid,label=int(label)))
                            records.append(record);fits[(candidate,kind,name,repeat)]=labels
                            return labels
                        except Exception as exc:
                            records.append(dict(dataset=dataset,candidate_id=candidate,algorithm=algorithm,k=k,kind=kind,scenario=name,
                                repeat=repeat,seed=seed,status='invalid',error=f'{type(exc).__name__}: {exc}',run_id=run_id))
                            return None
                    if algorithm=='kmeans':
                        for n_init,repeats,name in [(1,50,'single_start'),(50,20,'multi_start')]:
                            for repeat in range(repeats): evaluate(name,X,'initialization',repeat,seed_for('stability',dataset,name,repeat),n_init)
                    previous=None
                    for repeat in range(plan['subsampling']['repeats']):
                        seed=seed_for('stability',dataset,'subsample',repeat)
                        chosen=np.sort(np.random.default_rng(seed).choice(X.index.to_numpy(),math.floor(.8*len(X)),replace=False))
                        labels=evaluate('80percent',X.loc[chosen],'subsample',repeat,seed=42)
                        if previous is not None and labels is not None:
                            pairwise.append(dict(candidate_id=candidate,dataset=dataset,repeat_a=repeat-1,repeat_b=repeat,**shared_ari(previous,labels)))
                        previous=labels
                    for name,(matrix,kind,scaling) in scenarios.items(): evaluate(name,matrix,kind,scaling=scaling)
                    for fold in range(1,6):
                        omitted=set(data.assignments.loc[data.assignments.validation_fold.eq(fold),'participant_id'])
                        evaluate(f'omitted_saved_fold_{fold}',X.loc[~X.index.isin(omitted)],'fold_omission',fold)
                    print(candidate+': initialization/subsamples/features/coverage/fold omissions complete',flush=True)
            for k in plan['candidate_k']:
                agreement.append(dict(dataset=dataset,k=k,scenario='primary_full_development',**shared_ari(old_assign[f'kmeans_k{k}'],old_assign[f'agglomerative_ward_k{k}'])))
                for name in scenarios:
                    a=fits.get((f'{dataset}_kmeans_k{k}',scenarios[name][1],name,0))
                    b=fits.get((f'{dataset}_agglomerative_ward_k{k}',scenarios[name][1],name,0))
                    if a is not None and b is not None: agreement.append(dict(dataset=dataset,k=k,scenario=name,**shared_ari(a,b)))
    pd.DataFrame(records).to_csv(OUT/'stability_runs.csv',index=False)
    pd.DataFrame(local).to_csv(OUT/'perturbation_assignments.local.csv',index=False)
    pd.DataFrame(pairwise).to_csv(OUT/'subsample_pairwise_shared_ari.csv',index=False)
    pd.DataFrame(agreement).to_csv(OUT/'algorithm_agreement.csv',index=False)
    pd.DataFrame(profiles).to_csv(OUT/'candidate_profiles.csv',index=False)
    require(all(sha(p)==h for p,h in old.items()),'Original source changed')
    require(all(sha(p)==h for p,h in cache.items()),'Earlier model caches changed')
    require(inputs(source)==frozen['input_sha256'],'Stability inputs changed during run')
    evidence=dict(freeze_sha256=sha(FREEZE),runs=len(records),valid_runs=sum(r['status']=='valid' for r in records),
        original_source_files=len(old),original_source_changes=0,earlier_cache_files=len(cache),earlier_cache_changes=0,
        final_test_assignments=0,final_test_predictions=0,predictive_folds_changed=False,scaler_refitted_inside_every_perturbation=True)
    (REPORT/'clustering_stability_evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True);p.add_argument('--freeze',action='store_true');a=p.parse_args()
    (freeze if a.freeze else run)(a.source_root.resolve())
