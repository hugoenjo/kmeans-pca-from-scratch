"""PCA against its mathematical definition and against scikit-learn."""

import unittest

import numpy as np
from sklearn.decomposition import PCA as SkPCA

from unsupervised import PCA
from unsupervised.data import digits


class PCATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, _ = digits()

    def test_matches_sklearn_up_to_sign(self):
        ours = PCA(10).fit(self.x)
        theirs = SkPCA(10, svd_solver="full").fit(self.x)
        np.testing.assert_allclose(ours.explained_variance_, theirs.explained_variance_, rtol=1e-8)
        np.testing.assert_allclose(ours.explained_variance_ratio_,
                                   theirs.explained_variance_ratio_, rtol=1e-8)
        # Each axis may point the other way; |cos| between matching axes must be 1.
        cosines = np.abs(np.sum(ours.components_ * theirs.components_, axis=1))
        np.testing.assert_allclose(cosines, 1.0, atol=1e-8)

    def test_components_are_orthonormal(self):
        c = PCA(20).fit(self.x).components_
        np.testing.assert_allclose(c @ c.T, np.eye(20), atol=1e-10)

    def test_projected_variance_equals_eigenvalues(self):
        """The variance along each axis is the corresponding covariance eigenvalue."""
        pca = PCA(5).fit(self.x)
        z = pca.transform(self.x)
        np.testing.assert_allclose(z.var(axis=0, ddof=1), pca.explained_variance_, rtol=1e-8)
        eigenvalues = np.sort(np.linalg.eigvalsh(np.cov(self.x, rowvar=False)))[::-1][:5]
        np.testing.assert_allclose(pca.explained_variance_, eigenvalues, rtol=1e-8)

    def test_full_reconstruction_is_exact(self):
        pca = PCA().fit(self.x)
        np.testing.assert_allclose(pca.inverse_transform(pca.transform(self.x)), self.x, atol=1e-10)

    def test_reconstruction_error_drops_with_more_components(self):
        errors = []
        for k in (1, 5, 10, 30):
            pca = PCA(k).fit(self.x)
            errors.append(np.mean((pca.inverse_transform(pca.transform(self.x)) - self.x) ** 2))
        self.assertEqual(errors, sorted(errors, reverse=True))

    def test_variance_fraction(self):
        pca = PCA(0.9).fit(self.x)
        self.assertGreaterEqual(pca.explained_variance_ratio_.sum(), 0.9)
        self.assertLess(pca.explained_variance_ratio_[:-1].sum(), 0.9)

    def test_whitening_gives_unit_variance(self):
        pca = PCA(5, whiten=True).fit(self.x)
        z = pca.transform(self.x)
        np.testing.assert_allclose(z.var(axis=0, ddof=1), 1.0, rtol=1e-8)
        np.testing.assert_allclose(pca.inverse_transform(z), PCA(5).fit(self.x).inverse_transform(
            PCA(5).fit(self.x).transform(self.x)), atol=1e-10)

    def test_recovers_direction_of_correlated_data(self):
        rng = np.random.default_rng(0)
        t = rng.normal(size=500)
        x = np.c_[t, 2 * t] + rng.normal(scale=0.01, size=(500, 2))
        axis = PCA(1).fit(x).components_[0]
        np.testing.assert_allclose(np.abs(axis), np.array([1, 2]) / np.sqrt(5), atol=1e-3)


if __name__ == "__main__":
    unittest.main()
