"""
Train a network-intrusion (attack vs. normal) classifier on the NSL-KDD dataset.

Produces:
  model/pipeline.joblib     - full sklearn Pipeline (preprocessing + classifier)
  model/metrics.json        - held-out test metrics
  model/feature_schema.json - column names/types, for the FastAPI service & Evidently
  monitoring/reference_data.csv - a sample of the training data, used as the Evidently baseline
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"

COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [
    c for c in COLUMN_NAMES if c not in CATEGORICAL_FEATURES + ["label", "difficulty"]
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_split(filename: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename, names=COLUMN_NAMES)
    df["target"] = np.where(df["label"] == "normal", "normal", "attack")
    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])


def main():
    train_df = load_split("KDDTrain+.txt")
    test_df = load_split("KDDTest+.txt")

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["target"]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["target"]

    pipeline = build_pipeline()

    t0 = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, list(pipeline.classes_).index("attack")]

    metrics = {
        "trained_at_utc": pd.Timestamp.utcnow().isoformat(),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_time_seconds": round(train_time, 2),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision_attack": round(precision_score(y_test, y_pred, pos_label="attack"), 4),
        "recall_attack": round(recall_score(y_test, y_pred, pos_label="attack"), 4),
        "f1_attack": round(f1_score(y_test, y_pred, pos_label="attack"), 4),
        "roc_auc": round(roc_auc_score((y_test == "attack").astype(int), y_proba), 4),
        "confusion_matrix": {
            "labels": ["attack", "normal"],
            "matrix": confusion_matrix(y_test, y_pred, labels=["attack", "normal"]).tolist(),
        },
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True
        ),
        "class_balance_train": train_df["target"].value_counts(normalize=True).round(4).to_dict(),
        "class_balance_test": test_df["target"].value_counts(normalize=True).round(4).to_dict(),
    }

    joblib.dump(pipeline, BASE_DIR / "pipeline.joblib")

    with open(BASE_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    schema = {
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "feature_columns": FEATURE_COLUMNS,
        "target_classes": sorted(pipeline.classes_.tolist()),
        "categorical_values": {
            col: sorted(train_df[col].unique().tolist()) for col in CATEGORICAL_FEATURES
        },
    }
    with open(BASE_DIR / "feature_schema.json", "w") as f:
        json.dump(schema, f, indent=2)

    ref = X_train.sample(n=5000, random_state=42).copy()
    ref_pred = pipeline.predict(ref)
    ref_proba = pipeline.predict_proba(ref)[:, list(pipeline.classes_).index("attack")]
    ref["prediction"] = ref_pred
    ref["attack_probability"] = ref_proba
    ref.to_csv(BASE_DIR.parent / "monitoring" / "reference_data.csv", index=False)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
