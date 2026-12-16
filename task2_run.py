# Task 2 for one operating point, end to end.
#
#   python task2_run.py OP31            tune on the training windows, then train and evaluate
#   python task2_run.py OP31 --no-tune  skip tuning: reuse this OP's saved settings.json,
#                                       or the OP31 settings below if there is none
#   python task2_run.py OP31 --evaluate-only
#                                       rescore the saved detections against the annotations
#   python task2_run.py all [...]       the same for every operating point in turn
#
# Writes everything to results/task2/<OP>/:
#   forecast_mae.csv        MAE (and RMSE) per sensor on the normal test windows
#   thresholds.csv          99.9th-percentile threshold per sensor and model
#   detection_metrics.csv   segment precision, recall and F1 on the anomalous run
#   events.csv              per annotated event: detected or not, first detection, delay
#   detections_<model>.csv  one row per scored segment, with sensor-level evidence
#   forecasts.npz           forecasts in original units, for the dashboard
#   tuning_*.csv, settings.json
#   timeline.html / timeline.png   the detection timeline plot

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from task2_evaluate import (after_event, event_metrics, forecast_rmse, label_segments, load_events,
                            segment_metrics)
from task2_models import LSTMForecaster, PersistenceForecaster, TCNForecaster
from task2_starter import (SENSORS, fit_thresholds, forecast_mae, make_detections,
                           prepare_operating_point, score_forecasts)
from anomaly_annotations import OPS
from task2_tuning import tune_neural

DATA_DIR = "batch_distillation_dataset"
RESULTS_DIR = "results/task2"

# chosen by purged 5-fold cross-validation on the OP31 training windows
DEFAULT_A = {"hidden": 32, "use_level": False, "pool": 10, "epochs": 80}  # Model A, LSTM
DEFAULT_B = {"hidden": 32, "use_level": True, "pool": 5, "epochs": 50}    # Model B, TCN

# history step (s), hidden units or channels, and whether the network also sees
# the scaled readings themselves; balancing is always on
GRID = [{"hidden": h, "use_level": u, "pool": p} for p in (10, 5) for h in (32, 64) for u in (False, True)]


def tune(data, model_class, path):
    table = pd.DataFrame(tune_neural(data.train, model_class, GRID)).sort_values("cv_score")
    table.drop(columns="curve").to_csv(path, index=False)
    best = table.iloc[0]
    return {"hidden": int(best["hidden"]), "use_level": bool(best["use_level"]),
            "pool": int(best["pool"]), "epochs": int(best["epochs"])}


def choose_settings(data, out):
    return (tune(data, LSTMForecaster, out / "tuning_model_a.csv"),
            tune(data, TCNForecaster, out / "tuning_model_b.csv"))


def report(op, out, events, detections):
    """Everything that depends on the annotations: ground-truth labels,
    segment and event metrics, and the timeline plot. Saves and prints them.
    detections: {"Model A": frame from make_detections, ...}."""
    op_folder = f"{DATA_DIR}/{op}"
    metrics, event_rows = [], []
    for name, found in detections.items():
        found["truth"] = label_segments(found, events)
        found["truth_confirmed"] = label_segments(found, events[events["confirmed"]])

        # every annotated event, then only events of class ConfirmedAnomaly
        for label, column, subset in (("all annotated", "truth", events),
                                      ("confirmed only", "truth_confirmed", events[events["confirmed"]])):
            truth = found[column].to_numpy()
            row = segment_metrics(found["detected"].to_numpy(), truth)
            row["fp_within_10_min_after_event"] = int((found["detected"] & ~truth & after_event(found, subset)).sum())
            metrics.append({"model": name, "ground_truth": label, **row})
        event_rows.append(event_metrics(found, events).assign(model=name))
        found.to_csv(out / f"detections_{name.lower().replace(' ', '_')}.csv", index=False)

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / "detection_metrics.csv", index=False)
    event_table = pd.concat(event_rows, ignore_index=True)
    event_table.to_csv(out / "events.csv", index=False)

    pd.set_option("display.width", 160)
    print("\nSegment-level detection on the anomalous run")
    print(metrics.round(3).to_string(index=False))
    print("\nAnnotated events (one row per interval)")
    print(event_table[["model", "event_id", "detected", "first_detection", "delay_s",
                       "segments_flagged", "segments_in_event", "first_sensors"]].to_string(index=False))

    # the timeline plot: both trained models, not the persistence reference
    from task2_plot import detection_timeline
    shown = {k: detections[k] for k in ("Model A", "Model B")}
    run_ids = list(dict.fromkeys(detections["Model A"]["run_id"]))
    for run in run_ids:
        fig = detection_timeline(op_folder, run, events[events["run_id"] == run],
                                 {k: v[v["run_id"] == run] for k, v in shown.items()},
                                 title=f"{op} · {run} · Model A (LSTM) and Model B (TCN) detections")
        stem = "timeline" if len(run_ids) == 1 else f"timeline_{run}"
        fig.write_html(out / f"{stem}.html", include_plotlyjs="cdn")
        try:
            fig.write_image(out / f"{stem}.png", scale=2)
        except Exception as error:  # kaleido is optional
            print(f"PNG export skipped ({error}); the HTML version is saved.")


def evaluate_saved(op):
    """Rescore the saved detections against the annotations without
    retraining, for example after a change to how annotations are read."""
    out = Path(RESULTS_DIR) / op
    detections = {}
    for name in ("Model A", "Model B", "Persistence"):
        found = pd.read_csv(out / f"detections_{name.lower().replace(' ', '_')}.csv", float_precision="round_trip",
                            dtype={"run_id": str, "target_start_time": str, "detection_time": str})
        detections[name] = found.drop(columns=["truth", "truth_confirmed"], errors="ignore")
    run_ids = detections["Model A"]["run_id"].unique()
    events = pd.concat([load_events(f"{DATA_DIR}/{op}", run) for run in run_ids], ignore_index=True)
    report(op, out, events, detections)
    print(f"\nRescored {out}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", nargs="?", default="OP31", help="an operating point such as OP31, or all")
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="rescore saved detections against the annotations, no training")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for op in (OPS if args.op == "all" else [args.op]):
        if args.evaluate_only:
            evaluate_saved(op)
        else:
            train(op, args.no_tune, args.seed)


def train(op, no_tune, seed):
    """Tune (unless no_tune), train both models on one operating point,
    score them and save everything in results/task2/<op>/."""
    op_folder = f"{DATA_DIR}/{op}"
    out = Path(RESULTS_DIR) / op
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data = prepare_operating_point(op_folder)
    print(f"{op}: {len(data.train.X)} training, {len(data.normal_test.X)} normal test, "
          f"{len(data.anomalous_test.X)} anomalous test windows")

    saved_settings = out / "settings.json"
    if no_tune and saved_settings.exists():
        stored = json.load(open(saved_settings))
        settings_a, settings_b = stored["model_a"], stored["model_b"]
    elif no_tune:
        settings_a, settings_b = DEFAULT_A, DEFAULT_B
    else:
        settings_a, settings_b = choose_settings(data, out)
    print("Model A (LSTM):", settings_a)
    print("Model B (TCN): ", settings_b)

    # fresh instances for every operating point, fitted on data.train only
    models = {
        "Model A": LSTMForecaster(seed=seed, **settings_a),
        "Model B": TCNForecaster(seed=seed, **settings_b),
        "Persistence": PersistenceForecaster(),
    }

    run_ids = data.anomalous_test.segments["run_id"].unique()
    events = pd.concat([load_events(op_folder, run) for run in run_ids], ignore_index=True)

    mae, rmse, thresholds, detections, saved = {}, {}, {}, {}, {}
    for name, model in models.items():
        model.fit(data.train.X, data.train.y)

        normal_forecasts = model.predict(data.normal_test.X)
        normal_scores = score_forecasts(data.normal_test, normal_forecasts, data.scaler)
        mae[name] = forecast_mae(normal_scores)
        rmse[name] = forecast_rmse(data.normal_test, normal_forecasts, data.scaler)
        thresholds[name] = fit_thresholds(normal_scores)

        forecasts = model.predict(data.anomalous_test.X)
        scores = score_forecasts(data.anomalous_test, forecasts, data.scaler)
        detections[name] = make_detections(data.anomalous_test, scores, thresholds[name])
        key = name.lower().replace(" ", "_")
        saved[f"{key}_normal"] = data.scaler.inverse_transform(normal_forecasts)
        saved[f"{key}_anomalous"] = data.scaler.inverse_transform(forecasts)

    table = pd.concat({f"MAE {k}": v for k, v in mae.items()} | {f"RMSE {k}": v for k, v in rmse.items()}, axis=1)
    table.index.name = "sensor"
    table.to_csv(out / "forecast_mae.csv")
    limits = pd.concat(thresholds, axis=1)
    limits.index.name = "sensor"
    limits.to_csv(out / "thresholds.csv")
    np.savez_compressed(out / "forecasts.npz", **saved,
                        normal_observed=data.scaler.inverse_transform(data.normal_test.y),
                        anomalous_observed=data.scaler.inverse_transform(data.anomalous_test.y),
                        sensors=np.array(SENSORS))
    json.dump({"op": op, "seed": seed, "model_a": settings_a, "model_b": settings_b},
              open(out / "settings.json", "w"), indent=2)

    pd.set_option("display.width", 160)
    print("\nForecast error on the normal test windows (original units)")
    print(table.round(4).to_string())
    print("\nThresholds (99.9th percentile of normal test segment scores)")
    print(limits.round(4).to_string())

    report(op, out, events, detections)
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
