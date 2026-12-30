"""Load the fitted scaler and classifier and score one embedding."""

import sklearn
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_classifier(path):
    if sklearn.__version__ != "1.9.0":
        raise RuntimeError(
            f"RP121 requires scikit-learn 1.9.0. Found {sklearn.__version__}. Install requirements.txt in a fresh environment."
        )

    model = joblib.load(path)
    if (
        not isinstance(model, Pipeline)
        or len(model) != 2
        or not isinstance(model[0], StandardScaler)
        or not isinstance(model[1], LogisticRegression)
    ):
        raise ValueError(
            "Expected a fitted StandardScaler and logistic regression pipeline"
        )
    if model.n_features_in_ != 64 or not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Expected 64 features and BCR classes 0 and 1")
    return model


def predict(features, model):
    score = float(model.predict_proba(features[None, :])[0, 1])
    if not 0 <= score <= 1:
        raise ValueError("Invalid BCR score")
    return score


def read_threshold(path):
    import json

    protocol = json.loads(path.read_text())
    threshold = float(protocol["threshold_from_RP_OOF_for_80pct_specificity"])
    if not 0 < threshold < 1:
        raise ValueError("Invalid RP operating threshold")
    return threshold
