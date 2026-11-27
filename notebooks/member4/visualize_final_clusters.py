"""Fixed-cluster visualizations and post-selection descriptive summaries. No clustering fit."""
import argparse
import csv
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from participant_summaries import primary_matrix,REPO,REPORT,OUT as INPUT
from permutation_importance import sha,json_sha
from data_access import require

OUT=REPO/'results/member4/clustering_visualizations'
FIG=REPO/'results/member4/figures/clustering_final'
COLORS=['#3977a8','#d97929']
PRETTY={'mean_glucose_mg_dl':'Mean glucose','sd_glucose_mg_dl':'Glucose SD',
        'mean_absolute_change_15min_mg_dl':'Mean absolute\n15-minute change',
        'day_minus_night_glucose_mg_dl':'Daytime minus\nnighttime glucose'}


def profiles(X,Z,labels):
    require(len(X)==len(Z)==len(labels),'Profile dimensions mismatch')
    rows=[]
    for cluster in sorted(np.unique(labels)):
        mask=labels==cluster
        for i,feature in enumerate(X.columns):
            values=X.loc[mask,feature]
            rows.append(dict(cluster=int(cluster),feature=feature,participants=int(mask.sum()),
                mean=float(values.mean()),median=float(values.median()),q25=float(values.quantile(.25)),q75=float(values.quantile(.75)),
                sd=float(values.std()),standardized_mean=float(Z[mask,i].mean())))
    return pd.DataFrame(rows)


def pca_display(Z):
    pca=PCA(n_components=2,svd_solver='full')
    points=pca.fit_transform(Z)
    require(points.shape==(len(Z),2),'PCA output shape mismatch')
    np.testing.assert_allclose(points,pca.transform(Z),atol=1e-10)
    require(0<pca.explained_variance_ratio_.sum()<=1+1e-12,'Invalid explained variance')
    return pca,points


def clinical_descriptions(dataset,assignments,names):
    clinical=pd.read_csv(INPUT/f'{dataset}_clinical_descriptions.local.csv',dtype={'participant_id':'string'})
    joined=clinical.merge(assignments[['participant_id','cluster']],on='participant_id',how='inner',validate='many_to_one')
    joined.to_csv(OUT/f'{dataset}_clinical_join.local.csv',index=False)
    dictionary=pd.read_csv(REPO/f'reports/data_audit/{dataset}_participant_feature_dictionary.csv').set_index('feature')
    records=[]
    for feature,g in joined.groupby('feature',sort=False):
        categorical=feature in ['participant_sex','participant_sex_code']
        if categorical:
            valid=g.loc[g.status.eq('consistent')].copy()
            if feature=='participant_sex_code': valid['category']=pd.to_numeric(valid.value,errors='coerce').map({0:'Female',1:'Male'}).fillna('Unknown code')
            else: valid['category']=valid.value.astype(str)
            all_categories=sorted(valid.category.unique())
            counts=valid.groupby(['cluster','category']).size()
            suppress=any(0<int(n)<5 for n in counts)
            for cluster in sorted(assignments.cluster.unique()):
                gc=g.loc[g.cluster.eq(cluster)];den=int(gc.status.eq('consistent').sum())
                for category in all_categories:
                    n=int(counts.get((cluster,category),0))
                    records.append(dict(cluster=int(cluster),pattern=names[cluster],feature=feature,unit='categorical',
                        statistic=category,valid_participants=str(den),summary='suppressed for small category counts' if suppress else f'{n} ({100*n/den:.1f}%)' if den else 'no consistent values',
                        qualification='All categories suppressed across both patterns when any nonzero cell has n<5; no tests'))
        else:
            for cluster,gc in g.groupby('cluster'):
                values=pd.to_numeric(gc.loc[gc.status.eq('consistent'),'value'],errors='coerce').dropna()
                values=values.loc[np.isfinite(values)]
                n=len(values)
                summary=f'{values.median():.2f} [{values.quantile(.25):.2f}, {values.quantile(.75):.2f}]' if n>=5 else 'suppressed: fewer than 5 consistent values'
                records.append(dict(cluster=int(cluster),pattern=names[cluster],feature=feature,unit=dictionary.loc[feature,'unit'],
                    statistic='median [Q1,Q3]',valid_participants=str(n) if n==0 or n>=5 else '<5',summary=summary,
                    qualification='Only participant-consistent nonmissing values; inconsistent/missing values excluded; no tests'))
    table=pd.DataFrame(records);table.to_csv(OUT/f'{dataset}_post_selection_clinical_summary.csv',index=False)
    return table


def save(fig,dataset,kind):
    fig.tight_layout()
    for suffix in ['png','svg']:
        fig.savefig(FIG/f'{dataset}_{kind}.{suffix}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def main(source):
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    original={p:sha(p) for folder in ['models','reports','results','notebooks','data/processed'] for p in (source/folder).rglob('*') if p.is_file()}
    caches={p:sha(p) for p in (REPO/'models/member4').rglob('*') if p.is_file()}
    frozen_paths=[REPORT/f'{d}_final_clustering_configuration.json' for d in ['shanghai','cgmacros']]
    frozen_paths += [REPO/f'results/member4/clustering_stability/{d}_final_assignments.local.csv' for d in ['shanghai','cgmacros']]
    frozen={p:sha(p) for p in frozen_paths}
    records=[];clinical_tables={}
    plt.rcParams.update({'font.size':10,'axes.titlesize':12,'axes.labelsize':10,'svg.fonttype':'none'})
    for dataset in ['shanghai','cgmacros']:
        config=json.loads((REPORT/f'{dataset}_final_clustering_configuration.json').read_text())
        require(config['selection_status']=='selected_descriptive' and config['k']==2,'Expected fixed selected k=2')
        table=pd.read_csv(INPUT/f'{dataset}_primary_features.local.csv',dtype={'participant_id':'string'})
        assignments=pd.read_csv(REPO/f'results/member4/clustering_stability/{dataset}_final_assignments.local.csv',dtype={'participant_id':'string'})
        require(assignments.participant_id.is_unique and table.participant_id.tolist()==assignments.participant_id.tolist(),'Assignment/table roster or order changed')
        split=pd.read_csv(source/f'reports/modeling/{dataset}_split.csv',dtype={'participant_id':'string'})
        dev=set(split.loc[split.dataset_split.eq('development'),'participant_id'])
        require(set(table.participant_id).issubset(dev),'Non-development participant')
        model_path=REPO/config['candidate_model_path'];require(sha(model_path)==config['candidate_model_sha256'],'Selected model changed')
        cached=joblib.load(model_path);X=primary_matrix(table,config['features']);Z=cached['scaler'].transform(X)
        require(cached['roster_sha256']==json_sha(sorted(table.participant_id)),'Cached roster mismatch')
        labels=assignments.cluster.to_numpy();np.testing.assert_array_equal(labels,cached['estimator'].labels_)
        require(int(cached['scaler'].n_samples_seen_)==len(table),'Selected preprocessing participant count mismatch')
        profile=profiles(X,Z,labels)
        levels=profile.loc[profile.feature.eq('mean_glucose_mg_dl')].sort_values('mean').cluster.tolist()
        names={levels[0]:'Lower average glucose pattern',levels[1]:'Higher average glucose pattern'}
        color=dict(zip(levels,COLORS));profile['pattern']=profile.cluster.map(names)
        profile.to_csv(OUT/f'{dataset}_profile_summary.csv',index=False)
        score=pd.read_csv(REPO/f'results/member4/clustering/{dataset}_candidate_scores.csv')
        fig,axes=plt.subplots(1,2,figsize=(11,4.8))
        for algorithm,c in [('kmeans',COLORS[0]),('agglomerative_ward',COLORS[1])]:
            sub=score.loc[score.algorithm.eq(algorithm)]
            for ax,metric in zip(axes,['silhouette','davies_bouldin']):
                ax.plot(sub.k,sub[metric],marker='o',color=c,label='K-Means' if algorithm=='kmeans' else 'Ward Agglomerative')
                warning=sub.loc[sub.small_cluster_warning]
                ax.scatter(warning.k,warning[metric],facecolors='none',edgecolors=c,s=120,lw=1.8)
                ax.set_xticks(range(2,7));ax.set_xlabel('Number of clusters (k)');ax.grid(alpha=.18)
            chosen=sub.loc[sub.candidate_id.eq(config['selected_candidate_id'])]
            for ax,metric in zip(axes,['silhouette','davies_bouldin']):ax.scatter(chosen.k,chosen[metric],marker='*',s=180,color='black',zorder=5)
        axes[0].set_ylabel('Silhouette (higher is better)');axes[1].set_ylabel('Davies–Bouldin (lower is better)');axes[0].legend(fontsize=9)
        fig.suptitle(f'{dataset}: development-only candidate scores\nStar: fixed selected configuration; rings: small-cluster warnings',fontsize=13)
        save(fig,dataset,'candidate_metrics')
        counts=assignments.groupby('cluster').size().reindex(levels)
        fig,ax=plt.subplots(figsize=(8.5,4.5));ax.bar(range(2),counts,color=COLORS,width=.6)
        ax.set_xticks(range(2),['Lower average\nglucose pattern','Higher average\nglucose pattern']);ax.set_ylabel('Development participants')
        for i,n in enumerate(counts):ax.text(i,n+.6,f'{n} ({n/len(table):.1%})',ha='center')
        ax.set_ylim(0,max(counts)*1.22);ax.set_title(f'{dataset}: fixed K-Means k=2 cluster sizes (n={len(table)})')
        save(fig,dataset,'cluster_sizes')
        pca,coordinates=pca_display(Z)
        centroids=pca.transform(cached['estimator'].cluster_centers_)
        local=pd.DataFrame(coordinates,columns=['PC1','PC2']).assign(participant_id=table.participant_id,cluster=labels)
        local.to_csv(OUT/f'{dataset}_pca_coordinates.local.csv',index=False)
        pd.DataFrame(pca.components_.T,index=X.columns,columns=['PC1_loading','PC2_loading']).rename_axis('feature').to_csv(OUT/f'{dataset}_pca_loadings.csv')
        pd.DataFrame({'component':['PC1','PC2'],'explained_variance_ratio':pca.explained_variance_ratio_}).to_csv(OUT/f'{dataset}_pca_variance.csv',index=False)
        fig,ax=plt.subplots(figsize=(8.5,6))
        for cluster in levels:
            mask=labels==cluster;ax.scatter(coordinates[mask,0],coordinates[mask,1],s=38,alpha=.75,color=color[cluster],edgecolors='white',linewidths=.4,label=f'{names[cluster]} (n={mask.sum()})')
            ax.scatter(centroids[cluster,0],centroids[cluster,1],marker='X',s=180,color=color[cluster],edgecolors='black',linewidths=1)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)');ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        ax.set_title(f'{dataset}: PCA display of fixed clusters\nTwo PCs retain {pca.explained_variance_ratio_.sum():.1%}; clustering used all {X.shape[1]} selected features')
        ax.legend(fontsize=8,loc='best');ax.grid(alpha=.15)
        save(fig,dataset,'pca_scatter')
        heat=profile.pivot(index='cluster',columns='feature',values='standardized_mean').loc[levels,X.columns]
        fig,ax=plt.subplots(figsize=(9.5,4.4));limit=max(1.,float(np.abs(heat.to_numpy()).max()))
        image=ax.imshow(heat,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(X.shape[1]),[PRETTY[f] for f in X.columns]);ax.set_yticks(range(2),['Lower average\nglucose pattern','Higher average\nglucose pattern'])
        for i in range(2):
            for j in range(X.shape[1]):ax.text(j,i,f'{heat.iloc[i,j]:+.2f}',ha='center',va='center',color='white' if abs(heat.iloc[i,j])>limit*.6 else 'black')
        ax.set_title(f'{dataset}: standardized cluster means\nRelative to the same eligible participant table used for clustering')
        fig.colorbar(image,ax=ax,label='Mean z score');save(fig,dataset,'profile_heatmap')
        fig,axes=plt.subplots(2,2,figsize=(10,8));axes=axes.ravel()
        for ax,feature in zip(axes,X.columns):
            parts=[X.loc[labels==cluster,feature].to_numpy() for cluster in levels]
            box=ax.boxplot(parts,patch_artist=True,showfliers=False,tick_labels=['Lower average','Higher average'])
            for patch,c in zip(box['boxes'],COLORS):patch.set_facecolor(c);patch.set_alpha(.65)
            ax.set_title(PRETTY[feature].replace('\n',' '));ax.set_ylabel('mg/dL');ax.grid(axis='y',alpha=.15)
        for ax in axes[X.shape[1]:]:ax.set_visible(False)
        fig.suptitle(f'{dataset}: original-unit participant-feature distributions\nBoxes: Q1–Q3, line: median, whiskers: 1.5 IQR; individual/outlier markers hidden',fontsize=12)
        save(fig,dataset,'feature_distributions')
        clinical_tables[dataset]=clinical_descriptions(dataset,assignments,names)
        records.append(dict(dataset=dataset,participants=len(table),features=list(X.columns),cluster_names={str(k):v for k,v in names.items()},
            counts={str(int(k)):int(v) for k,v in counts.items()},pca_explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
            pca_total_variance=float(pca.explained_variance_ratio_.sum()),pca_solver='full',pca_fits=1,clustering_refits=0,predictive_model_calls=0,
            selected_configuration_sha256=frozen[REPORT/f'{dataset}_final_clustering_configuration.json'],selected_model_sha256=sha(model_path)))
    require(all(sha(p)==h for p,h in original.items()),'Original source changed')
    require(all(sha(p)==h for p,h in caches.items()),'Model caches changed')
    require(all(sha(p)==h for p,h in frozen.items()),'Fixed configurations/assignments changed after clinical inspection')
    evidence=dict(datasets=records,source_files=len(original),source_changes=0,cached_files=len(caches),cached_changes=0,
        fixed_assignment_changes=0,final_test_predictions=0,clustering_refits=0,predictive_models_rerun=0,
        figures_per_dataset=5,formats=['png','svg'],identifier_policy='No participant IDs in any figure; exact coordinates and clinical joins are local-only')
    (REPORT/'clustering_visualization_evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    write_report(records,clinical_tables,evidence)
    print(json.dumps(evidence,indent=2))


def write_report(records,clinical_tables,evidence):
    report=['# Participant-clustering visual interpretation','',
        'Both datasets use the already selected descriptive K-Means k=2 configurations (seed 42, n_init=50). Existing fitted scalers, estimators and assignments are reused without refitting clusters or predictive models. PCA is newly fitted only to display the standardized selected feature space in two dimensions; its coordinates never enter cluster fitting or selection. Shanghai uses four features and 80 participants; CGMacros uses three features and 35 participants after the previously documented coverage exclusion.', '',
        'Names below are relative within each dataset. “Higher average glucose pattern” and “Lower average glucose pattern” order the existing labels by mean glucose; they are not clinical categories or evidence of medical causation. Feature profiles help describe the chosen partition but are not independent validation because the same features formed the clusters.']
    for record in records:
        dataset=record['dataset'];profile=pd.read_csv(OUT/f'{dataset}_profile_summary.csv')
        clinical=clinical_tables[dataset]
        decision=pd.read_csv(REPO/'results/member4/clustering_stability/configuration_decision_table.csv')
        s=decision.loc[decision.candidate_id.eq(f'{dataset}_kmeans_k2')].iloc[0]
        report += ['',f'## {dataset}','',
            f"Cluster sizes: {record['counts']}. Two-dimensional PCA retains **{record['pca_total_variance']:.1%}** of standardized feature variance (PC1 {record['pca_explained_variance_ratio'][0]:.1%}, PC2 {record['pca_explained_variance_ratio'][1]:.1%}). Remaining dimensions can change apparent overlap; plotted separation alone does not validate clusters. X markers show projected original-space K-Means centers, not centers fitted in PCA space.", '',
            f"The fixed solution has silhouette {s.silhouette:.3f}, DBI {s.davies_bouldin:.3f}, subsampling median/p10 ARI {s.subsample_median_ari:.3f}/{s.subsample_p10_ari:.3f}, and feature-sensitivity median ARI {s.feature_median_ari:.3f}. These perturbation summaries are descriptive, not confidence intervals. K-Means k=3 remains a documented alternative, and Ward was less stable under participant subsampling.", '',
            '| Pattern | n | Mean glucose | Glucose SD | Daytime minus nighttime |','|---|---:|---:|---:|---:|']
        for cluster in sorted(profile.cluster.unique(),key=lambda c:profile.loc[profile.cluster.eq(c)&profile.feature.eq('mean_glucose_mg_dl'),'mean'].item()):
            group=profile.loc[profile.cluster.eq(cluster)].set_index('feature')
            report.append(f"| {group.pattern.iloc[0]} | {group.participants.iloc[0]} | {group.loc['mean_glucose_mg_dl','mean']:.2f} | {group.loc['sd_glucose_mg_dl','mean']:.2f} | {group.loc['day_minus_night_glucose_mg_dl','mean']:.2f} |")
        report += ['', 'Entries are cluster means of participant-level summaries, in mg/dL. The higher-average group also has greater average observed variability and a larger daytime-minus-nighttime difference. This is a relative description of observed recording windows. It does not establish a diagnosis, treatment need or physiological cause.']
        if dataset=='shanghai':
            dynamics=profile.loc[profile.feature.eq('mean_absolute_change_15min_mg_dl')].sort_values('mean')
            report += ['', 'Mean participant absolute 15-minute changes are '+ ' versus '.join(f'{r.mean:.2f}' for r in dynamics.itertuples())+' mg/dL in the lower- and higher-change groups respectively.']
        for kind,title in [('candidate_metrics','Silhouette and Davies–Bouldin across k'),('cluster_sizes','Cluster sizes'),('pca_scatter','PCA display'),('profile_heatmap','Standardized profiles'),('feature_distributions','Original-unit distributions')]:
            report += ['',f'![{title}](../../results/member4/figures/clustering_final/{dataset}_{kind}.png)']
        report += ['', '### Post-selection demographic/clinical descriptions','',
            'These summaries were computed only after the configuration and assignment hashes were fixed. They cannot change the chosen clusters. Only one consistent, nonmissing value per participant/feature is used; inconsistent Shanghai clinical records are excluded feature by feature. No tests, p-values or adjusted clinical comparisons are performed. Different valid denominators, small cohorts and potential confounding limit interpretation. Values below are observational descriptions, not external validation.', '',
            '| Pattern | Clinical variable | Unit | Valid n | Statistic | Summary |','|---|---|---|---:|---|---|']
        for r in clinical.itertuples():report.append(f'| {r.pattern} | {r.feature} | {r.unit} | {r.valid_participants} | {r.statistic} | {r.summary} |')
        report += ['', 'Numeric summaries are median [Q1,Q3] when at least five consistent values exist. Small nonzero categorical cells suppress the entire variable across both patterns. CGMacros laboratory units remain those declared as “dataset laboratory unit”; no HbA1c unit conversion is inferred. These are post hoc descriptions only.']
        for feature in ['participant_age','participant_bmi']:
            subset=clinical.loc[clinical.feature.eq(feature)&clinical.statistic.eq('median [Q1,Q3]')]
            if len(subset)==2 and not subset.summary.str.contains('suppressed').any():
                ordered=subset.set_index('pattern').reindex(['Lower average glucose pattern','Higher average glucose pattern'])
                report += ['',f"Post-selection {feature} summaries (lower-average versus higher-average pattern): {ordered.summary.iloc[0]} (valid n={ordered.valid_participants.iloc[0]}) versus {ordered.summary.iloc[1]} (valid n={ordered.valid_participants.iloc[1]}). These differences or similarities are unadjusted descriptions; no causal or significance claim follows, and neither variable influenced selection."]
    report += ['', '## Coverage, privacy and reproduction','',
        'The clustering feature construction excludes one CGMacros participant for inadequate recording coverage; all 80 Shanghai participants were retained. Irregular sampling, gaps, selection of forecasting-eligible records and the Shanghai session metadata limitation remain. The PCA projection, sample distributions and heatmaps describe these particular feature definitions; they cannot establish discrete biological participant types. Shanghai feature-representation sensitivity remains material even though subsampling agreement is high.', '',
        'Identifier-free PCA scatters show one point per eligible participant and no hover data or ID labels. Exact coordinate/identity associations and clinical joins are local-only *.local.csv files. Distribution figures show aggregate boxes without individual or outlier markers. No new participant-linked outputs are intended for publication. PNG and SVG files are saved for each of five figure types per dataset, alongside aggregate profile, loading, variance and clinical-description tables.', '',
        f"All {evidence['source_files']} original source files and {evidence['cached_files']} cached files retain their hashes. Both selected configurations and local assignments are unchanged. No clinical variable was used to refit/reselect clusters. No predictive model or clustering estimator was rerun. Only two PCA display fits were performed. No final-test predictions or assignments were generated.", '',
        '```powershell\npython -B notebooks/member4/test_clustering_visualizations.py\npython -B notebooks/member4/visualize_final_clusters.py --source-root C:\\Users\\mssmo\\Documents\\glucose\\Smart_Glucose_Work\n```','',
        'PCA reference: [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).', '',
        '**Final-test evaluation: NOT STARTED.**']
    (REPORT/'clustering_visual_interpretation.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    paths=[p for p in OUT.glob('*') if p.is_file() and not p.name.endswith('.local.csv')]+list(FIG.glob('*'))
    paths += [REPORT/'clustering_visual_interpretation.md',REPORT/'clustering_visualization_evidence.json',Path(__file__),REPO/'notebooks/member4/test_clustering_visualizations.py']
    with (REPORT/'clustering_visualization_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['relative_path','size_bytes','sha256']);writer.writeheader()
        for p in sorted(set(paths)):writer.writerow(dict(relative_path=p.relative_to(REPO).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source-root',required=True,type=Path)
    main(parser.parse_args().source_root.resolve())
