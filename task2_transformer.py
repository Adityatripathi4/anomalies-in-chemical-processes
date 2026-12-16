# Model C: a Transformer forecaster, trained and scored exactly like Models
# A and B. Same windows from task2_starter, same tuning grid and purged
# 5-fold cross-validation on the training windows, same 99.9th-percentile
# thresholds on the normal test windows and the same any-sensor rule.
#
#   python task2_transformer.py OP31          one operating point
#   python task2_transformer.py OP31 OP10     several, one after the other
#   python task2_transformer.py all           every operating point
#
# Writes results/task2/<OP>/transformer/:
#   settings.json, tuning_model_c.csv, forecast_mae.csv, thresholds.csv,
#   detections_model_c.csv, detection_metrics.csv, events.csv, forecasts_model_c.npz
# Models A and B and their files are not touched.

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anomaly_annotations import OPS
from task2_evaluate import (after_event, event_metrics, forecast_rmse, label_segments, load_events,
                            segment_metrics)
from task2_models import TransformerForecaster
from task2_run import DATA_DIR, GRID, RESULTS_DIR
from task2_starter import (fit_thresholds, forecast_mae, make_detections, prepare_operating_point,
                           score_forecasts)
from task2_tuning import tune_neural

NAME = "Model C"


def train(op, seed=0):
    began = time.time()
    op_folder = f"{DATA_DIR}/{op}"
    out = Path(RESULTS_DIR) / op / "transformer"
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data = prepare_operating_point(op_folder)
    print(f"{op}: {len(data.train.X)} training, {len(data.normal_test.X)} normal test, "
          f"{len(data.anomalous_test.X)} anomalous test windows", flush=True)

    table = pd.DataFrame(tune_neural(data.train, TransformerForecaster, GRID, seed=seed)).sort_values("cv_score")
    table.drop(columns="curve").to_csv(out / "tuning_model_c.csv", index=False)
    best = table.iloc[0]
    settings = {"hidden": int(best["hidden"]), "use_level": bool(best["use_level"]),
                "pool": int(best["pool"]), "epochs": int(best["epochs"])}
    print(f"{op}: Model C (Transformer) {settings}, CV score {best['cv_score']:.3f}", flush=True)

    model = TransformerForecaster(seed=seed, **settings).fit(data.train.X, data.train.y)
    normal_forecasts = model.predict(data.normal_test.X)
    normal_scores = score_forecasts(data.normal_test, normal_forecasts, data.scaler)
    mae = forecast_mae(normal_scores)
    rmse = forecast_rmse(data.normal_test, normal_forecasts, data.scaler)
    thresholds = fit_thresholds(normal_scores)

    forecasts = model.predict(data.anomalous_test.X)
    scores = score_forecasts(data.anomalous_test, forecasts, data.scaler)
    found = make_detections(data.anomalous_test, scores, thresholds)

    run_ids = data.anomalous_test.segments["run_id"].unique()
    events = pd.concat([load_events(op_folder, run) for run in run_ids], ignore_index=True)
    found["truth"] = label_segments(found, events)
    found["truth_confirmed"] = label_segments(found, events[events["confirmed"]])
    metrics = []
    for label, column, subset in (("all annotated", "truth", events),
                                  ("confirmed only", "truth_confirmed", events[events["confirmed"]])):
        truth = found[column].to_numpy()
        row = segment_metrics(found["detected"].to_numpy(), truth)
        row["fp_within_10_min_after_event"] = int((found["detected"] & ~truth & after_event(found, subset)).sum())
        metrics.append({"model": NAME, "ground_truth": label, **row})

    pd.DataFrame(metrics).to_csv(out / "detection_metrics.csv", index=False)
    event_metrics(found, events).assign(model=NAME).to_csv(out / "events.csv", index=False)
    found.to_csv(out / "detections_model_c.csv", index=False)
    table = pd.concat({f"MAE {NAME}": mae, f"RMSE {NAME}": rmse}, axis=1)
    table.index.name = "sensor"
    table.to_csv(out / "forecast_mae.csv")
    limits = thresholds.rename(NAME).to_frame() if isinstance(thresholds, pd.Series) else pd.DataFrame({NAME: thresholds})
    limits.index.name = "sensor"
    limits.to_csv(out / "thresholds.csv")
    np.savez_compressed(out / "forecasts_model_c.npz",
                        model_c_normal=data.scaler.inverse_transform(normal_forecasts),
                        model_c_anomalous=data.scaler.inverse_transform(forecasts))
    json.dump({"op": op, "seed": seed, "model_c": settings}, open(out / "settings.json", "w"), indent=2)

    print(pd.DataFrame(metrics).round(3).to_string(index=False))
    print(f"{op}: done in {(time.time() - began) / 60:.1f} min, saved to {out}/", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ops", nargs="+", help="operating points such as OP31, or all")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for op in (OPS if args.ops == ["all"] else args.ops):
        train(op, args.seed)


if __name__ == "__main__":
    main()
