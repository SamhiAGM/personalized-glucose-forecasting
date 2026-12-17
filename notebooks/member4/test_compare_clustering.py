"""Focused candidate-metric and multi-criterion selection checks."""
import unittest
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans,AgglomerativeClustering
from compare_clustering import score_candidate,pareto_frontier


class CandidateChecks(unittest.TestCase):
    def test_metrics_are_label_invariant(self):
        Z=np.array([[-2.,0],[-2.1,.1],[-1.9,-.1],[2.,0],[2.1,.1],[1.9,-.1]])
        labels=np.array([0,0,0,1,1,1])
        a=score_candidate(Z,labels,2); b=score_candidate(Z,1-labels,2)
        self.assertAlmostEqual(a['silhouette'],b['silhouette'])
        self.assertAlmostEqual(a['davies_bouldin'],b['davies_bouldin'])
        self.assertEqual(a['min_cluster_size'],3)
        self.assertGreater(a['silhouette'],.8)

    def test_degenerate_partition_rejected(self):
        with self.assertRaisesRegex(ValueError,'distinct clusters'):
            score_candidate(np.ones((5,2)),np.zeros(5),2)

    def test_pareto_preserves_metric_tradeoffs(self):
        table=pd.DataFrame({'silhouette':[.5,.4,.3,.5],'davies_bouldin':[.8,.6,.9,.8]})
        self.assertEqual(pareto_frontier(table),[0,1,3])

    def test_seed_and_ward_distance_are_explicit(self):
        rng=np.random.default_rng(42); Z=rng.normal(size=(30,3))
        a=KMeans(n_clusters=3,n_init=50,random_state=42).fit_predict(Z)
        b=KMeans(n_clusters=3,n_init=50,random_state=42).fit_predict(Z)
        np.testing.assert_array_equal(a,b)
        labels=AgglomerativeClustering(n_clusters=3,linkage='ward',metric='euclidean').fit_predict(Z)
        self.assertEqual(len(np.unique(labels)),3)


if __name__=='__main__': unittest.main()
