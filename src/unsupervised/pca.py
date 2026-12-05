"""Principal component analysis via the singular value decomposition.

For centred data X (n × d), the SVD X = U S Vᵀ gives the principal axes as the
rows of Vᵀ and the variance along axis k as S_k² / (n − 1). Using the SVD
instead of eigendecomposing the covariance matrix XᵀX / (n − 1) avoids forming
that matrix, which squares the condition number and loses precision.
"""

import numpy as np


class PCA:
    def __init__(self, n_components=None, whiten=False):
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        n, d = x.shape
        self.mean_ = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - self.mean_, full_matrices=False)

        # SVD signs are arbitrary: make the largest-magnitude loading of each
        # component positive so results are reproducible.
        signs = np.sign(vt[np.arange(len(vt)), np.argmax(np.abs(vt), axis=1)])
        vt *= signs[:, None]

        variance = s**2 / (n - 1)
        k = self._resolve_n_components(variance, min(n, d))
        self.n_components_ = k
        self.components_ = vt[:k]
        self.explained_variance_ = variance[:k]
        self.explained_variance_ratio_ = variance[:k] / variance.sum()
        self.singular_values_ = s[:k]
        return self

    def _resolve_n_components(self, variance, max_k):
        nc = self.n_components
        if nc is None:
            return max_k
        if isinstance(nc, float) and 0 < nc < 1:
            # Smallest k that keeps at least this fraction of the variance.
            cumulative = np.cumsum(variance) / variance.sum()
            return int(np.searchsorted(cumulative, nc) + 1)
        if not 1 <= nc <= max_k:
            raise ValueError(f"n_components must be between 1 and {max_k}")
        return int(nc)

    def transform(self, x):
        z = (np.asarray(x, dtype=float) - self.mean_) @ self.components_.T
        if self.whiten:
            z /= np.sqrt(self.explained_variance_)
        return z

    def fit_transform(self, x):
        return self.fit(x).transform(x)

    def inverse_transform(self, z):
        z = np.asarray(z, dtype=float)
        if self.whiten:
            z = z * np.sqrt(self.explained_variance_)
        return z @ self.components_ + self.mean_
