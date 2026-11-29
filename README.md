# MP251 — Rooftop Solar Energy (Surat)

End-to-end MLOps pipeline for the **Surat Rooftop Solar Cooperative**: predict
daily energy production (`energy_kwh`) from weather, panel and location data,
serve it through a FastAPI container, and monitor/retrain it as new data
arrives.

| | |
|---|---|
| **Group** | G229 |
| **Problem** | MP251 |
| **Faculty** | Upasna Joshi |
| **Batch** | 33 |

## Group members

| Enrolment no. | Name |
|---|---|
| S24CSEU2455 | Parasgoyal |
| S24CSEU1505 | PIYUSHKHULBEY |
| S24CSEU1475 | ArchishaDas |
| S24CSEU1488 | HARSHITBATRA |
| S24CSEU1495 | VeereshRajput |

## Pipeline at a glance

```
data/raw/*.csv  ->  clean (src/mp251/data.py)  ->  train + MLflow (src/mp251/train.py)
                                                          |
                                                          v
                                        models/model.joblib  ->  FastAPI (app/main.py)
                                                          |            |
                                                          |            v
                                                          |      Docker / Kubernetes
                                                          v
                              predict holdout (src/mp251/predict.py) -> predictions/
```

| Stage | Scope | Status |
|---|---|---|
| 1 | Repository, DVC, data exploration, the seven data problems | ✅ Done |
| 2 | Cleaning code, MLflow tracking + registry, tests | ✅ Done |
| 3 | FastAPI, Docker, GitHub Actions, Kubernetes, JSON logging | ✅ Done |
| 4 | Drift (PSI), retraining (v2), promotion rule, final holdout predictions | ✅ Done |

## Repository layout

```
README.md                     this file
GROUP.md                      group details
PROBLEM.md                    the client brief
STUDENT_HANDBOOK.md           course rules and marking scheme
params.yaml                   all settings (paths, features, cleaning, candidates)
requirements.txt              pinned dependencies
findings.yaml                 the filled-in marking form
reports/findings.yaml         the same form at the path the handbook lists
pytest.ini                    pytest config (pythonpath = src .)

src/mp251/__init__.py
src/mp251/config.py           loads params.yaml, resolves paths
src/mp251/data.py             loading, cleaning and feature selection
src/mp251/model.py            preprocessing + regressor pipeline factory
src/mp251/audit.py            finds the seven data problems in train.csv
src/mp251/train.py            trains candidates, logs to MLflow, registers @champion
src/mp251/monitor.py          PSI, MAE by area, retrain v2, promotion rule
src/mp251/predict.py          predicts the holdout file with the champion model

app/main.py                   FastAPI service: POST /predict, GET /health
app/logging_config.py         JSON log formatter (stdout)

tests/                        pytest suite (API, data cleaning, model)
data/raw/train.csv.dvc        DVC pointer for train.csv
data/raw/later.csv.dvc        DVC pointer for later.csv
data/raw/holdout_features.csv holdout features (committed)
models/model.joblib           champion model loaded by the service
predictions/holdout_predictions.csv

Dockerfile                    python:3.12-slim image, mp251-api:1.0
.dockerignore
.github/workflows/ci.yml      runs pytest on push / pull request
k8s/deployment.yaml           Deployment mp251-api, 2 replicas
k8s/service.yaml              Service mp251-svc, port 80 -> 8000
mlflow.db                     MLflow tracking + model registry (SQLite)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# The CSVs are tracked by DVC (train.csv and later.csv are not in git).
# Either pull from a configured DVC remote, or copy the originals from the
# project zip into data/raw/ and run:
dvc checkout
```

`holdout_features.csv` is committed directly, so no DVC pull is needed for it.

---

## Stage 1 — Repository, DVC and data exploration

- `dvc init` + `dvc add data/raw/train.csv data/raw/later.csv`; only the
  `.dvc` pointer files are committed.
- `train.csv` (~1000 rows, Jan–Jun 2026) is the messy file; `later.csv`
  (300 rows, Jul–Aug 2026) is clean and arrives after go-live;
  `holdout_features.csv` (250 rows, Sep 2026) has no target.
- Each of the seven data-problem checks lives in `src/mp251/audit.py` and is
  run against `train.csv` with `PYTHONPATH=src python -m mp251.audit`; the
  results are summarised below and go into `findings.yaml`.

### The seven data problems in `train.csv`

| Kind | Present? | Details |
|---|---|---|
| `leaking_column` | No | `train.csv` and `holdout_features.csv` share the same 10 non-target columns; no post-event column exists. |
| `unit_mixup` | **Yes** | `panel_area_m2` for `area = Old City` was recorded in cm² instead of m². Wrong value = right value × **10000**. |
| `sentinel_value` | **Yes** | `cloud_cover_pct` contains the value **999** on **63** rows instead of a blank. |
| `duplicate_rows` | No | `df.duplicated().sum() == 0`. |
| `stuck_sensor` | No | No numeric column shows a long run of one repeated value when sorted by date. |
| `target_typos` | **Yes** | **10** targets in `energy_kwh` were typed with an extra zero (10× too big). There is a clear gap: max normal value 54.56, typo values 183.1–422.0. |
| `spelling_variants` | No | `roof_type` and `area` have consistent spellings in `train.csv`; `later.csv` uses the same levels. |

The cleaning thresholds/factors live in `params.yaml` under `cleaning:`, so the
code never hard-codes them.

---

## Stage 2 — Cleaning, training and the model registry

### Cleaning (`src/mp251/data.py`)

1. Drop exact duplicate rows (none in the real file, but the code is safe).
2. Divide `panel_area_m2` by **10000** for `Old City` rows.
3. Replace `cloud_cover_pct == 999` with `NaN`, then fill with the column
   median.
4. Divide `energy_kwh` by **10** where it exceeds the typo threshold (100).
5. Keep only the eight API features plus the target.

The model therefore never sees a column that will be missing at prediction
time.

### Training (`src/mp251/train.py`)

```bash
PYTHONPATH=src python -m mp251.train
```

- Reads every setting from `params.yaml`.
- Logs to `sqlite:///mlflow.db` in the repository root (committed).
- Every run logs `data_sha256` (SHA-256 of the original `train.csv`) and an
  `mae_*` metric.
- Tries three candidates on the same validation split:
  `rf_default`, `rf_shallow`, `hgb`.
- The winner is refit on all cleaned rows as **v1**, registered in MLflow as
  `mp251-energy`, and given the alias **`champion`**.
- The model is also written to `models/model.joblib` (with its run id) for the
  API to load.

Registry details:

| Item | Value |
|---|---|
| Experiment | `mp251-rooftop-solar` |
| Registered model | `mp251-energy` |
| Champion alias | `champion` (currently v2) |
| v1 run id | `558b5ca0501b4c7b97b550e260a0840e` |
| v2 run id | `3ad2a75fb332460389084a6321b62a0e` |

### Tests

```bash
pytest
```

The suite builds its own small DataFrame in `tests/conftest.py`, so it runs
without the CSVs (they are not in git). It covers:

- the unit mix-up, sentinel value, target typos and duplicate removal
  (`tests/test_data.py`),
- the pipeline's feature set, finite predictions and unseen categories
  (`tests/test_model.py`),
- PSI, the 5% promotion rule and cleaning a file that arrives later
  (`tests/test_monitor.py`),
- `/health`, `/predict`, and the two rejection rules plus a missing field
  (`tests/test_api.py`).

---

## Stage 3 — Service, container, CI and Kubernetes

### API (`app/main.py`)

| Endpoint | Behaviour |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `POST /predict` | Returns `{"prediction": <kWh>}` |

The request schema contains exactly the eight client fields. The client's two
rules are enforced by pydantic, so bad input returns **422** before reaching
the model:

- `temp_c` must be `<= 75`
- `panel_area_m2` must be `>= 4`

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl -s http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "panel_area_m2": 42.5,
    "sunshine_hours": 7.2,
    "temp_c": 33.0,
    "dust_days": 9,
    "panel_age_yr": 4.5,
    "cloud_cover_pct": 35,
    "roof_type": "flat",
    "area": "Old City"
  }'
```

### Logging (`app/logging_config.py`)

One JSON object per line on **stdout**, no log files. Each prediction logs
latency, the prediction and the request fields; no personal data is logged.

### Docker

```bash
docker build -t mp251-api:1.0 .
docker run -p 8000:8000 mp251-api:1.0
```

`requirements.txt` is installed before the source is copied, so dependency
layers are cached. The image exposes `8000` and runs uvicorn with
`--host 0.0.0.0 --port 8000`.

### CI (`.github/workflows/ci.yml`)

Triggers on `push` and `pull_request`, installs `requirements.txt` on Python
3.12 and runs `pytest`.

### Kubernetes (`k8s/`)

| Setting | Value |
|---|---|
| Deployment | `mp251-api` |
| Service | `mp251-svc` |
| Image | `mp251-api:1.0` |
| Replicas | `2` |
| Container port | `8000` |
| Service port | `80` → `8000` |
| Readiness probe | `GET /health` on `8000` |
| Liveness probe | `GET /health` on `8000`, longer initial delay |

The Service selector (`app: mp251-api`) matches the Pod labels.

```bash
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
```

---

## Stage 4 — Drift, retraining and final predictions

Everything in this stage is computed by `src/mp251/monitor.py`:

```bash
PYTHONPATH=src python -m mp251.monitor
```

It reads the settings under `monitoring:` in `params.yaml` (10 bins, 70/30
split, 5% promotion bar) and prints the exact block that goes into
`findings.yaml`.

### 4.1 Population Stability Index (PSI)

PSI between cleaned `train.csv` and `later.csv`, 10 quantile bins:

```
PSI = Σ (actual% - expected%) × ln(actual% / expected%)
```

| Column | PSI |
|---|---|
| `temp_c` | **5.7613** |
| `cloud_cover_pct` | 0.1058 |
| `panel_age_yr` | 0.0791 |
| `dust_days` | 0.0676 |
| `sunshine_hours` | 0.0554 |
| `panel_area_m2` | 0.0239 |

`temp_c` moved the most by a wide margin: July–August is much hotter than the
January–June training months, so the model is now serving outside the range
it learned.

### 4.2 v1 performance by area

v1's MAE on `later.csv`, separately for each `area`:

| Area | MAE (kWh) |
|---|---|
| `New Colony` | **9.359** |
| `Old City` | 5.550 |
| `Industrial` | 4.732 |

`New Colony` is now served worst — its error is twice the `Industrial` group's.

### 4.3 Retrain v2

1. Sort `later.csv` by `date`.
2. Take the **first 70%** (210 rows) and append it to the cleaned `train.csv`.
3. Retrain the same pipeline as **v2** (the champion's candidate settings are
   read back from MLflow) and register it as version 2 of `mp251-energy`.
4. Evaluate both models on the **last 30%** (90 rows, late August).

| Model | MAE on the check rows (kWh) |
|---|---|
| v1 | 5.548 |
| v2 | **2.961** |

### 4.4 Promotion rule

```
2.961 <= 0.95 × 5.548 = 5.271   ->  promote
```

v2's MAE is 46.6% lower, so the decision is **promote**: the `champion` alias
now points at v2 and `models/model.joblib` was refreshed with the v2 run id.
The v2 run also logs `data_sha256`, `mae_check_v1`, `mae_check_v2` and one
`psi_<column>` metric per feature.

### 4.5 Final holdout predictions

```bash
PYTHONPATH=src python -m mp251.predict
```

Writes `predictions/holdout_predictions.csv` with exactly two columns,
`record_id,prediction`, and one row per holdout record (250 rows). The script
cross-checks `models/model.joblib` against the registry's `@champion` run id
and warns if they differ. It also detects whether the holdout file actually
contains the `Old City` unit mix-up before rescaling, so a clean holdout is not
altered.

### 4.6 The form

`findings.yaml` is complete: the seven data problems come from
`PYTHONPATH=src python -m mp251.audit` and the monitoring block from
`mp251.monitor`. `reports/findings.yaml` is the same file at the path the
handbook lists, so keep the two copies identical. Run the submission
self-check in `STUDENT_HANDBOOK.md` section 13 before submitting.

---

## Command reference

| Task | Command |
|---|---|
| Install | `pip install -r requirements.txt` |
| Fetch data | `dvc pull` |
| Audit the data problems | `PYTHONPATH=src python -m mp251.audit` |
| Train + register | `PYTHONPATH=src python -m mp251.train` |
| Drift + retrain v2 | `PYTHONPATH=src python -m mp251.monitor` |
| Tests | `pytest` |
| Run API | `uvicorn app.main:app --host 0.0.0.0 --port 8000` |
| Build image | `docker build -t mp251-api:1.0 .` |
| Run image | `docker run -p 8000:8000 mp251-api:1.0` |
| Deploy | `kubectl apply -f k8s/` |
| Holdout predictions | `PYTHONPATH=src python -m mp251.predict` |