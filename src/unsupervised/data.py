"""Datasets. All of them ship with scikit-learn, so nothing is downloaded."""

import numpy as np
from sklearn.datasets import load_digits, load_sample_image


def digits():
    """1,797 handwritten digits, 8×8 pixels flattened to 64 features in [0, 1]."""
    data = load_digits()
    return data.data / 16.0, data.target


def photo(name="china.jpg"):
    """A 427×640 RGB photo with values in [0, 1]."""
    return np.asarray(load_sample_image(name), dtype=float) / 255.0
