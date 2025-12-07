import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ----------------------------------------------------------------------
#  Helper: identify macro columns
# ----------------------------------------------------------------------




class FoldWisePCA(BaseEstimator, TransformerMixin):
    """
    A transformer that:
      - fits StandardScaler + PCA(n_components=1) on the TRAIN fold only,
      - transforms both train and test folds,
      - returns the 1-dimensional PCA factor.

    Prevents leakage of future macro information.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=1, random_state=0)

    def fit(self, X):
        X_scaled = self.scaler.fit_transform(X)
        self.pca.fit(X_scaled)
        return self

    def transform(self, X):
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled).ravel()
