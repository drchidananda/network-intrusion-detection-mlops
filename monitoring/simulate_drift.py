"""
Simulate a production traffic window with drift relative to the training
baseline, score it with the deployed model, and generate an Evidently AI
drift report (feature drift + prediction drift).

Two "current" windows are built:
  1. natural_drift  - the untouched NSL-KDD KDDTest+ split. This set is
     well known in the literature to contain attack subtypes absent from
     KDDTrain+, so it already exhibits real distribution shift.
  2. injected_drift - natural_drift with an additional synthetic shift
     layered on top (a simulated DDoS/exfiltration event), to produce a
     second, more severe monitoring snapshot.

Outputs (in monitoring/):
  drift_report_week1_natural.html
  drift_report_week2_injected.html
  drift_summary.json   - machine-readable rollup used in the written report
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
MODEL_DIR = REPO_ROOT / "model"
DATA_DIR = REPO_ROOT / "data"

with open(MODEL_DIR / "feature_schema.json") as f:
    SCHEMA = json.load(f)

FEATURE_COLUMNS = SCHEMA["feature_columns"]
CATEGORICAL = SCHEMA["categorical_features"]
NUMERIC = SCHEMA["numeric_features"]

RAW_COLUMN_ORDER = [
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
COLUMN_NAMES = RAW_COLUMN_ORDER

pipeline = joblib.load(MODEL_DIR / "pipeline.joblib")
CLASSES = list(pipeline.classes_)
ATTACK_IDX = CLASSES.index("attack")


def score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["prediction"] = pipeline.predict(df[FEATURE_COLUMNS])
    out["attack_probability"] = pipeline.predict_proba(df[FEATURE_COLUMNS])[:, ATTACK_IDX]
    return out


def inject_synthetic_drift(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Layer a synthetic 'DDoS + exfiltration burst' on top of real test traffic."""
    rng = np.random.default_rng(seed)
    df = df.copy()

    # Simulated volumetric DDoS burst: push a subset of connections toward udp/icmp
    # with very high `count`/`srv_count` and near-zero `dst_bytes` (SYN/UDP flood shape).
    ddos_share = 0.15
    ddos_idx = df.sample(frac=ddos_share, random_state=seed).index
    df.loc[ddos_idx, "protocol_type"] = rng.choice(["udp", "icmp"], size=len(ddos_idx))
    df.loc[ddos_idx, "count"] = rng.integers(200, 511, size=len(ddos_idx))
    df.loc[ddos_idx, "srv_count"] = rng.integers(200, 511, size=len(ddos_idx))
    df.loc[ddos_idx, "dst_bytes"] = 0
    df.loc[ddos_idx, "serror_rate"] = rng.uniform(0.8, 1.0, size=len(ddos_idx))
    df.loc[ddos_idx, "srv_serror_rate"] = rng.uniform(0.8, 1.0, size=len(ddos_idx))

    # Simulated data-exfiltration burst: a smaller subset with abnormally large
    # src_bytes (an upstream feature-pipeline / traffic-shape change, independent
    # of the DDoS rows above).
    exfil_share = 0.05
    exfil_idx = df.drop(index=ddos_idx, errors="ignore").sample(
        frac=exfil_share, random_state=seed + 1
    ).index
    df["src_bytes"] = df["src_bytes"].astype(float)
    df.loc[exfil_idx, "src_bytes"] = df.loc[exfil_idx, "src_bytes"].abs() * rng.uniform(
        50, 200, size=len(exfil_idx)
    ) + 50000
    df.loc[exfil_idx, "duration"] = rng.integers(500, 5000, size=len(exfil_idx))

    return df


def build_evidently_dataset(df: pd.DataFrame) -> Dataset:
    definition = DataDefinition(
        numerical_columns=NUMERIC + ["attack_probability"],
        categorical_columns=CATEGORICAL + ["prediction"],
    )
    return Dataset.from_pandas(df, data_definition=definition)


def run_report(reference: pd.DataFrame, current: pd.DataFrame, out_path: Path) -> dict:
    ref_ds = build_evidently_dataset(reference)
    cur_ds = build_evidently_dataset(current)

    report = Report(metrics=[DataDriftPreset()])
    result = report.run(reference_data=ref_ds, current_data=cur_ds)
    result.save_html(str(out_path))

    result_dict = result.dict()
    return result_dict


def summarize(result_dict: dict) -> dict:
    """Pull the headline drift numbers out of Evidently's result payload."""
    summary = {
        "dataset_drift_share": None,
        "drifted_columns_count": None,
        "total_columns_checked": None,
        "per_column_drift": [],
    }
    per_column = []
    for metric in result_dict.get("metrics", []):
        name = metric.get("metric_name", "")
        value = metric.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            summary["dataset_drift_share"] = value.get("share")
            summary["drifted_columns_count"] = value.get("count")
        elif name.startswith("ValueDrift") and value is not None:
            # metric_name looks like: ValueDrift(column=src_bytes,method=...,threshold=0.1)
            col = name.split("column=")[-1].split(",")[0]
            method = name.split("method=")[-1].split(",threshold")[0] if "method=" in name else None
            per_column.append({"column": col, "method": method, "score": value})

    summary["total_columns_checked"] = len(per_column)
    per_column.sort(key=lambda x: x["score"], reverse=True)
    summary["per_column_drift"] = per_column
    summary["top_drifted_columns"] = per_column[:10]
    return summary


def main():
    train_df = pd.read_csv(DATA_DIR / "KDDTrain+.txt", names=COLUMN_NAMES)
    test_df = pd.read_csv(DATA_DIR / "KDDTest+.txt", names=COLUMN_NAMES)

    reference = score(train_df[FEATURE_COLUMNS].sample(n=5000, random_state=42))

    natural_current = score(test_df[FEATURE_COLUMNS].sample(n=5000, random_state=42))

    injected_raw = inject_synthetic_drift(test_df[FEATURE_COLUMNS].sample(n=5000, random_state=99))
    injected_current = score(injected_raw)

    results = {}
    results["week1_natural"] = run_report(
        reference, natural_current, BASE_DIR / "drift_report_week1_natural.html"
    )
    results["week2_injected"] = run_report(
        reference, injected_current, BASE_DIR / "drift_report_week2_injected.html"
    )

    summary = {
        "reference_size": len(reference),
        "week1_natural": {
            **summarize(results["week1_natural"]),
            "current_size": len(natural_current),
            "predicted_attack_rate": round(float((natural_current["prediction"] == "attack").mean()), 4),
        },
        "week2_injected": {
            **summarize(results["week2_injected"]),
            "current_size": len(injected_current),
            "predicted_attack_rate": round(float((injected_current["prediction"] == "attack").mean()), 4),
        },
        "reference_predicted_attack_rate": round(float((reference["prediction"] == "attack").mean()), 4),
    }

    with open(BASE_DIR / "drift_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
