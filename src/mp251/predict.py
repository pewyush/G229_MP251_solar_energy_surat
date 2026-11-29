"""Predict the holdout file with the @champion model.

Usage (from the repo root):  python -m mp251.predict     (with PYTHONPATH=src)
                        or:  python src/mp251/predict.py
Writes predictions/holdout_predictions.csv with columns record_id,prediction.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `mp251` importable

import joblib
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from mp251.config import load_params, resolve
from mp251.data import clean, features, load_frame

OUTPUT = "predictions/holdout_predictions.csv"


def champion_run_id(params: dict) -> str | None:
    """run id of the registry's @champion, to cross-check models/model.joblib."""
    try:
        mlflow.set_tracking_uri(f"sqlite:///{resolve(params['paths']['mlflow_db'])}")
        name = params["training"]["registered_model"]
        return MlflowClient().get_model_version_by_alias(name, "champion").run_id
    except Exception as exc:
        print(f"could not read @champion from MLflow: {exc!r}")
        return None


def prepare_holdout(raw: pd.DataFrame, cleaning: dict) -> pd.DataFrame:
    """Apply the training cleaning, but never drop rows and only fix a unit
    problem that is really present in this file."""
    cleaning = dict(cleaning)
    group = raw["area"] == cleaning["unit_fix_area"]
    ratio = (
        raw.loc[group, "panel_area_m2"].median() / raw.loc[~group, "panel_area_m2"].median()
    )
    print(f"Old City / other panel_area median ratio in holdout: {ratio:.2f}")
    if not ratio > cleaning["unit_fix_factor"] / 10:
        cleaning["unit_fix_factor"] = 1  # holdout already in m2: leave it alone
        print("  -> no unit mix-up in holdout, not rescaling")
    cleaned = clean(raw, cleaning)
    assert len(cleaned) == len(raw), "cleaning dropped holdout rows"
    return cleaned


def main() -> None:
    params = load_params()
    artifact = joblib.load(resolve(params["paths"]["model"]))
    pipeline, run_id = artifact["pipeline"], artifact["run_id"]
    registry_run = champion_run_id(params)
    print(f"model.joblib run {run_id}; registry @champion run {registry_run}")
    if registry_run and registry_run != run_id:
        print("WARNING: models/model.joblib is not the registry champion")

    raw = load_frame(resolve(params["paths"]["holdout"]))
    cleaned = prepare_holdout(raw, params["cleaning"])
    x = features(cleaned, params, with_target=False)
    print("missing values per column before predict:\n", x.isna().sum()[lambda s: s > 0])

    predictions = pipeline.predict(x)
    out = resolve(OUTPUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record_id": raw["record_id"], "prediction": predictions}).to_csv(
        out, index=False
    )
    print(f"wrote {len(raw)} rows to {out}")
    print(pd.Series(predictions).describe())


if __name__ == "__main__":
    main()
