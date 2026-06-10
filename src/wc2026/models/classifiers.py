import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def train_logreg(X, y, sample_weight=None):
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")),
    ])
    pipe.fit(X, y, lr__sample_weight=sample_weight)
    return pipe


def train_xgb(X, y, sample_weight=None):
    # class weighting via per-sample weights merged with recency weights upstream
    clf = XGBClassifier(
        objective="multi:softprob", num_class=3, n_estimators=300,
        max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, eval_metric="mlogloss", tree_method="hist",
    )
    clf.fit(X, y, sample_weight=sample_weight)
    return clf
