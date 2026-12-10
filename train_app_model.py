"""Train the model used by the Streamlit app (app.py).

- Uses the 10 claim attributes that the app asks for. They were chosen because
  they carry signal: who was at fault, the policy type, vehicle details and
  claim history. Month, weekday, age and gender, which the first version of the
  app used, score about the same as a random guess (ROC-AUC ~0.53).
- Year is left out on purpose: the data only covers 1994-1996, so it cannot
  help with new claims.
- Evaluated with 5-fold stratified cross-validation plus a held-out test set.
  The imbalance (6% fraud) is handled with class weights inside the model,
  so no synthetic samples ever reach the test data.

Usage:
    python train_app_model.py
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 42

CATEGORICAL = [
    "Fault", "BasePolicy", "VehicleCategory", "AddressChange_Claim", "PastNumberOfClaims",
    "AgeOfVehicle", "VehiclePrice", "PoliceReportFiled", "AgentType",
]
NUMERIC = ["Deductible"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "FraudFound_P"


def build_model():
    encode = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)],
        remainder="passthrough",
    )
    model = HistGradientBoostingClassifier(
        categorical_features=list(range(len(CATEGORICAL))),
        max_iter=300,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=SEED,
    )
    return Pipeline([("encode", encode), ("model", model)])


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "fraud_oracle.csv"))
    X, y = df[FEATURES], df[TARGET].astype(int)
    print(f"Claims: {len(df)} | fraud rate: {y.mean():.1%}")

    cv = cross_validate(
        build_model(), X, y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        scoring=["roc_auc", "average_precision"],
    )
    print(f"5-fold CV  ROC-AUC {cv['test_roc_auc'].mean():.3f} ± {cv['test_roc_auc'].std():.3f} | "
          f"PR-AUC {cv['test_average_precision'].mean():.3f} ± {cv['test_average_precision'].std():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    model = build_model().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    print(f"Test set   ROC-AUC {roc_auc_score(y_test, proba):.3f} | "
          f"PR-AUC {average_precision_score(y_test, proba):.3f} (random guess = {y_test.mean():.3f})")
    print(classification_report(y_test, (proba >= 0.5).astype(int), digits=3))

    precision, recall, _ = precision_recall_curve(y_test, proba)
    for target_recall in (0.9, 0.8, 0.5):
        best = precision[recall >= target_recall].max()
        print(f"Precision when catching {target_recall:.0%} of fraud: {best:.3f}")

    final = build_model().fit(X, y)  # the app uses a model trained on all the data
    os.makedirs(os.path.join(ROOT, "model"), exist_ok=True)
    with open(os.path.join(ROOT, "model", "fraud_model.pkl"), "wb") as f:
        pickle.dump(final, f)
    print("Saved model/fraud_model.pkl")


if __name__ == "__main__":
    main()
