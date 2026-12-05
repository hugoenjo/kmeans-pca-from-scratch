"""K-means and clustering metrics."""

import unittest

import numpy as np
from sklearn.cluster import KMeans as SkKMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import silhouette_score as sk_silhouette

from unsupervised import KMeans, adjusted_rand_index, cluster_accuracy, silhouette_score
from unsupervised.data import digits
from unsupervised.kmeans import squared_distances


def blobs(seed=0, n=50):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=float)
    labels = np.repeat(np.arange(4), n)
    return centers[labels] + rng.normal(size=(4 * n, 2)), labels


class KMeansTests(unittest.TestCase):
    def test_recovers_well_separated_blobs(self):
        x, y = blobs()
        model = KMeans(4, random_state=0).fit(x)
        self.assertEqual(adjusted_rand_index(y, model.labels_), 1.0)

    def test_inertia_never_increases(self):
        x, _ = digits()
        model = KMeans(10, n_init=1, random_state=1).fit(x)
        history = np.array(model.inertia_history_)
        self.assertTrue(np.all(np.diff(history) <= 1e-9 * history[0]))
        self.assertGreater(model.n_iter_, 1)

    def test_inertia_matches_definition(self):
        x, _ = blobs(1)
        model = KMeans(4, random_state=0).fit(x)
        manual = sum(np.sum((x[model.labels_ == j] - c) ** 2)
                     for j, c in enumerate(model.cluster_centers_))
        self.assertAlmostEqual(model.inertia_, manual, places=6)

    def test_as_good_as_sklearn_on_digits(self):
        x, _ = digits()
        ours = KMeans(10, n_init=10, random_state=0).fit(x).inertia_
        theirs = SkKMeans(10, n_init=10, random_state=0).fit(x).inertia_
        self.assertLess(ours, theirs * 1.01)

    def test_kmeans_plus_plus_beats_random_init_on_average(self):
        x, _ = digits()
        def mean_inertia(init):
            return np.mean([KMeans(10, init=init, n_init=1, random_state=s).fit(x).inertia_
                            for s in range(8)])
        self.assertLess(mean_inertia("k-means++"), mean_inertia("random"))

    def test_predict_agrees_with_labels_and_seed_is_reproducible(self):
        x, _ = blobs(2)
        a = KMeans(4, random_state=5).fit(x)
        b = KMeans(4, random_state=5).fit(x)
        np.testing.assert_array_equal(a.predict(x), a.labels_)
        np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)

    def test_duplicate_points_do_not_break_it(self):
        x = np.array([[0.0, 0.0]] * 6 + [[5.0, 5.0]] * 2)
        model = KMeans(3, n_init=3, random_state=0).fit(x)
        self.assertEqual(model.cluster_centers_.shape, (3, 2))
        self.assertAlmostEqual(model.inertia_, 0.0)

    def test_squared_distances(self):
        a = np.array([[0.0, 0.0], [3.0, 4.0]])
        np.testing.assert_allclose(squared_distances(a, a), [[0, 25], [25, 0]])


class MetricTests(unittest.TestCase):
    def test_silhouette_matches_sklearn(self):
        x, _ = blobs(3, n=30)
        labels = np.random.default_rng(0).integers(0, 3, len(x))
        for lab in (labels, KMeans(4, random_state=0).fit_predict(x)):
            self.assertAlmostEqual(silhouette_score(x, lab), sk_silhouette(x, lab), places=10)

    def test_ari_matches_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            a, b = rng.integers(0, 4, 100), rng.integers(0, 5, 100)
            self.assertAlmostEqual(adjusted_rand_index(a, b), adjusted_rand_score(a, b), places=12)

    def test_ari_ignores_label_names(self):
        a = np.array([0, 0, 1, 1, 2, 2])
        self.assertEqual(adjusted_rand_index(a, (a + 1) % 3 + 7), 1.0)

    def test_cluster_accuracy(self):
        self.assertAlmostEqual(cluster_accuracy([0, 0, 1, 1], [5, 5, 5, 9]), 0.75)


if __name__ == "__main__":
    unittest.main()
