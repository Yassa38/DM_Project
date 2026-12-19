"""Custom preprocessing step shared by the notebook and the Streamlit app."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# In the Pima dataset a value of 0 in these columns is physiologically impossible,
# so it really means "not measured" (a missing value).
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Replace impossible zeros with NaN so that the imputer can handle them."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        cols = list(self.columns or [])
        X[cols] = X[cols].astype(float).mask(X[cols] == 0)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_
