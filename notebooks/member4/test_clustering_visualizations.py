"""Numeric checks for display-only PCA and fixed-label profile summaries."""
import unittest
import numpy as np
import pandas as pd
from visualize_final_clusters import profiles,pca_display


class VisualizationChecks(unittest.TestCase):
    def test_pca_variance_and_projection_consistency(self):
        rng=np.random.default_rng(42);Z=rng.normal(size=(40,4))
        pca,coordinates=pca_display(Z)
        self.assertEqual(coordinates.shape,(40,2))
        np.testing.assert_allclose(coordinates,pca.transform(Z),atol=1e-10)
        total_variance=np.var(Z,axis=0,ddof=1).sum()
        residual=np.sum((Z-pca.inverse_transform(coordinates))**2)
        self.assertAlmostEqual(residual,39*total_variance*(1-pca.explained_variance_ratio_.sum()),places=8)

    def test_profiles_preserve_original_units_and_fixed_labels(self):
        X=pd.DataFrame({'mean_glucose_mg_dl':[100.,110.,150.,170.],'sd_glucose_mg_dl':[10.,20.,30.,40.]})
        labels=np.array([1,1,0,0]);before=labels.copy()
        Z=(X.to_numpy()-X.mean().to_numpy())/X.std(ddof=0).to_numpy()
        summary=profiles(X,Z,labels)
        row=summary.loc[summary.cluster.eq(1)&summary.feature.eq('mean_glucose_mg_dl')].iloc[0]
        self.assertEqual(row['mean'],105.)
        self.assertEqual(row['participants'],2)
        self.assertEqual(row['median'],105.)
        np.testing.assert_array_equal(labels,before)

    def test_profile_dimensions_rejected(self):
        with self.assertRaisesRegex(ValueError,'dimensions'):
            profiles(pd.DataFrame({'x':[1.,2.]}),np.zeros((2,1)),np.array([0]))


if __name__=='__main__':unittest.main()
