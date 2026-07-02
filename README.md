# Network Intrusion Detection Service

A production-style MLOps pipeline: a scikit-learn intrusion classifier trained on NSL-KDD, served through FastAPI, containerized with Docker, and monitored for data/prediction drift with Evidently AI — the full lifecycle from training to production monitoring, not just a notebook.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.139-009688.svg)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E.svg)](https://scikit-learn.org/)
[![Evidently AI](https://img.shields.io/badge/Evidently%20AI-0.7-8A2BE2.svg)](https://www.evidentlyai.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This service classifies network connection records as `normal` or `attack` using a RandomForest model trained on the [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) benchmark dataset. It demonstrates a complete, minimal MLOps loop:

1. **Train** — reproducible scikit-learn pipeline (preprocessing + model) with tracked metrics.
2. **Serve** — a FastAPI prediction API with full request validation.
3. **Containerize** — a Dockerfile ready to deploy to Render or Railway.
4. **Monitor** — an Evidently AI drift pipeline that compares production-like traffic against the training baseline and flags data/prediction drift.

Full write-up of model performance, limitations, and monitoring results: [`MLOps_Monitoring_Report.docx`](MLOps_Monitoring_Report.docx).

## Architecture

```
              ┌──────────────┐     ┌───────────────────┐     ┌────────────────┐
  NSL-KDD  →  │  train.py    │ →   │  pipeline.joblib   │ →   │  FastAPI (app/) │ → predictions
  dataset     │ (sklearn)    │     │ (preproc + model)  │     │  /predict       │
              └──────────────┘     └───────────────────┘     └───────┬────────┘
                                                                       │ served requests logged
                                                                       ▼
                                                          ┌─────────────────────────┐
                                                          │ monitoring/simulate_drift│
                                                          │  (Evidently AI reports)  │
                                                          └─────────────────────────┘
```

## Project structure

```
├── app/
│   ├── main.py          FastAPI service: /predict, /predict/batch, /health, /model/info
│   └── schemas.py       Pydantic request/response models (full field validation)
├── model/
│   ├── train.py         Trains the RandomForest pipeline on NSL-KDD
│   ├── pipeline.joblib  Trained sklearn Pipeline (preprocessing + model)
│   ├── metrics.json     Held-out test metrics
│   └── feature_schema.json
├── monitoring/
│   ├── simulate_drift.py               Builds simulated production windows and runs Evidently
│   ├── reference_data.csv              Training-sample baseline for drift comparisons
│   ├── drift_report_week1_natural.html Interactive Evidently report (natural drift)
│   ├── drift_report_week2_injected.html Interactive Evidently report (injected DDoS burst)
│   └── drift_summary.json
├── data/                 KDDTrain+.txt / KDDTest+.txt (NSL-KDD)
├── Dockerfile
├── render.yaml            Render Blueprint config
├── railway.json           Railway deploy config
├── requirements.txt
└── MLOps_Monitoring_Report.docx
```

## Quickstart

```bash
git clone <your-repo-url>.git
cd <your-repo>
pip install -r requirements.txt

# optional: retrain from scratch (pipeline.joblib is already committed)
python model/train.py

# run the API
uvicorn app.main:app --reload
# → http://127.0.0.1:8000/docs
```

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
    "src_bytes": 232, "dst_bytes": 8153, "land": 0, "wrong_fragment": 0,
    "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
    "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
    "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
    "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
    "count": 5, "srv_count": 5, "serror_rate": 0.2, "srv_serror_rate": 0.2,
    "rerror_rate": 0, "srv_rerror_rate": 0, "same_srv_rate": 1.0,
    "diff_srv_rate": 0, "srv_diff_host_rate": 0, "dst_host_count": 30,
    "dst_host_srv_count": 255, "dst_host_same_srv_rate": 1.0,
    "dst_host_diff_srv_rate": 0, "dst_host_same_src_port_rate": 0.03,
    "dst_host_srv_diff_host_rate": 0.04, "dst_host_serror_rate": 0.03,
    "dst_host_srv_serror_rate": 0.01, "dst_host_rerror_rate": 0,
    "dst_host_srv_rerror_rate": 0.01
  }'
```

```json
{"prediction": "normal", "attack_probability": 0.000154, "model_version": "rf-nsl-kdd-1.0.0"}
```

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Classify a single connection record |
| `/predict/batch` | POST | Classify a list of connection records |
| `/health` | GET | Liveness + model-loaded status |
| `/model/info` | GET | Model version and held-out test metrics |
| `/docs` | GET | Interactive OpenAPI/Swagger UI |

## Model performance

Evaluated on NSL-KDD's held-out `KDDTest+` split (22,544 records):

| Metric | Value |
|---|---|
| Accuracy | 0.765 |
| ROC-AUC | 0.965 |
| Precision (attack) | 0.968 |
| Recall (attack) | 0.608 |
| F1 (attack) | 0.747 |

Accuracy is lower than a typical training-fold score because `KDDTest+` deliberately includes attack subtypes absent from training — a known, intentional property of NSL-KDD used to test generalization to novel attacks. Full discussion, confusion matrix, and error analysis are in the [monitoring report](MLOps_Monitoring_Report.docx).

## Monitoring & drift detection

`monitoring/simulate_drift.py` compares a training-sample baseline against two simulated production windows using [Evidently AI](https://www.evidentlyai.com/)'s `DataDriftPreset`:

| Window | Columns drifted | Notes |
|---|---|---|
| Week 1 — natural (`KDDTest+`) | 18 / 43 (41.9%) | Real distribution shift from novel attack types |
| Week 2 — injected DDoS/exfiltration burst | 20 / 43 (46.5%) | `srv_count` correctly surfaces as the top drift driver |

Open the interactive reports directly in a browser: [`drift_report_week1_natural.html`](monitoring/drift_report_week1_natural.html), [`drift_report_week2_injected.html`](monitoring/drift_report_week2_injected.html).

## Deployment

The repo is deploy-ready as-is:

- **Render** — connect the repo; `render.yaml` defines the Docker web service and health check.
- **Railway** — connect the repo; `railway.json` defines the Docker build and health check.
- **Local Docker**:
  ```bash
  docker build -t intrusion-api .
  docker run -p 8000:8000 intrusion-api
  ```

## Limitations

- Binary framing (`normal`/`attack`) only — no attack-subtype classification.
- NSL-KDD's features are pre-aggregated dataset statistics; a real deployment needs an upstream feature pipeline (e.g., Zeek/NetFlow) reproducing the same definitions.
- No adversarial-robustness testing.
- Default 0.5 decision threshold — not tuned against a real cost matrix (false negatives are typically costlier than false positives in security contexts).
- Traffic patterns are from a 1998/99-era capture (as reprocessed into NSL-KDD); this is a methodology demonstration, not a detector tuned for modern traffic.

Full limitations discussion: [`MLOps_Monitoring_Report.docx`](MLOps_Monitoring_Report.docx).

## Tech stack

Python · scikit-learn · FastAPI · Pydantic · Docker · Evidently AI · Render / Railway

## License

[MIT](LICENSE)
