"""
train_model.py
Trains a machine learning model to predict employee attrition.
Saves the trained model and preprocessing pipeline.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)

RANDOM_STATE = 42

def load_data(path="employee_data.csv"):
    df = pd.read_csv(path)
    if "EmployeeID" in df.columns:
        df = df.drop(columns=["EmployeeID"])
    return df

def build_preprocessor(feature_df):
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = feature_df.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return preprocessor, numeric_cols, cat_cols

def train():
    df = load_data()
    X = df.drop(columns=["Attrition"])
    y = df["Attrition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor, num_cols, cat_cols = build_preprocessor(X)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, random_state=RANDOM_STATE
        ),
    }

    results = {}
    best_name, best_pipeline, best_score = None, None, -1

    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        results[name] = (acc, auc)
        print(f"\n🔹 {name}")
        print(f"   Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Stay", "Leave"]))

        if auc > best_score:
            best_score = auc
            best_name = name
            best_pipeline = pipe

    print(f"\n🏆 Best model: {best_name} (ROC-AUC = {best_score:.4f})")

    # Save artifacts
    with open("attrition_model.pkl", "wb") as f:
        pickle.dump(best_pipeline, f)

    with open("model_metadata.pkl", "wb") as f:
        pickle.dump({
            "model_name": best_name,
            "numeric_cols": num_cols,
            "categorical_cols": cat_cols,
            "feature_columns": X.columns.tolist(),
            "results": results,
        }, f)

    print("💾 Saved: attrition_model.pkl, model_metadata.pkl")
    return best_pipeline


if __name__ == "__main__":
    train()