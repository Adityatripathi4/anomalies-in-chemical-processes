"""Shared Task 2 pipeline for the batch distillation project.

Requires NumPy and pandas. Run this workflow once per operating point.
The CSVs are assumed to be in acquisition order, with one row per second.

Which helper should I call?
    prepare_operating_point  Before training. Gives you train, normal_test, and
                             anomalous_test windows for one operating point.
    score_forecasts          After prediction. Gives one error per segment
                             and sensor. Use it on both test sets.
    forecast_mae             Use normal test scores to report MAE per sensor.
    fit_thresholds           Use normal test scores to set one threshold per sensor.
    make_detections          Use anomalous test scores and those thresholds to
                             get detection flags and timestamps.

Train both models on data.train.X and data.train.y in your own notebook or
script. Prepare the data once per operating point and share it between the
two models. Fit new instances of both models for each operating point.

Example after implementing a model with fit() and predict():
    data = prepare_operating_point("batch_distillation_dataset/OP31")

    # Repeat these steps independently for each forecaster.
    model.fit(data.train.X, data.train.y)
    normal_forecasts = model.predict(data.normal_test.X)
    normal_scores = score_forecasts(data.normal_test, normal_forecasts, data.scaler)
    print(forecast_mae(normal_scores))
    thresholds = fit_thresholds(normal_scores)

    forecasts = model.predict(data.anomalous_test.X)
    scores = score_forecasts(data.anomalous_test, forecasts, data.scaler)
    detections = make_detections(data.anomalous_test, scores, thresholds)

The model receives X shaped (windows, 180, 11) and predicts scaled readings
shaped (windows, 30, 11), in the supplied sensor order. Fit the model using
data.train only. The normal test split is for MAE and threshold estimation.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SENSORS = (
    "FT703", "FT704", "FYI702", "PDI701", "PDI702", "PY23",
    "T703", "T705", "T709", "T711", "T712",
)
HISTORY = 180
HORIZON = 30
STRIDE = 30
TEST_EVERY = 5
THRESHOLD_QUANTILE = 0.999


@dataclass
class SensorScaler:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values):
        return ((values - self.mean) / self.scale).astype(np.float32)

    def inverse_transform(self, values):
        return values * self.scale + self.mean


@dataclass
class Windows:
    X: np.ndarray
    y: np.ndarray
    segments: pd.DataFrame


@dataclass
class PreparedData:
    train: Windows
    normal_test: Windows
    anomalous_test: Windows
    scaler: SensorScaler


# Used by prepare_operating_point to read one CSV.
def load_recording(csv_path):
    """Read the fixed columns while preserving the original row order."""
    columns = ["Time", *SENSORS]
    frame = pd.read_csv(csv_path, usecols=columns, dtype={"Time": "string"})
    frame = frame.loc[:, columns]
    values = frame.loc[:, list(SENSORS)].to_numpy(dtype=np.float64)
    if frame["Time"].isna().any() or not np.isfinite(values).all():
        raise ValueError(f"{csv_path}: missing time or non-finite sensor value")
    return frame


# Find valid starting rows before making input and target windows.
def window_starts(n_rows):
    """Return all complete 180 + 30 sample window starts for one recording."""
    return np.arange(0, n_rows - HISTORY - HORIZON + 1, STRIDE, dtype=int)


# Split each normal recording before training either model.
def split_normal_starts(n_rows):
    """Assign windows 0, 5, 10, ... of one normal recording to the test set."""
    starts = window_starts(n_rows)
    is_test = np.arange(starts.size) % TEST_EVERY == 0
    return starts[~is_test], starts[is_test]


# Compute scaling parameters from the normal training rows.
def fit_training_scaler(recordings):
    """Fit on each raw row covered by a training window, counted once."""
    training_rows = []
    for _, frame, starts in recordings:
        covered = np.zeros(len(frame), dtype=bool)
        for start in starts:
            covered[start:start + HISTORY + HORIZON] = True
        training_rows.append(frame.loc[covered, list(SENSORS)].to_numpy(dtype=np.float64))

    values = np.concatenate(training_rows)
    if len(values) == 0:
        raise ValueError("No complete normal training windows were found.")
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale == 0] = 1.0
    return SensorScaler(mean, scale)


# Build the arrays and keep the forecast timestamps for the dashboard.
def build_windows(recordings, scaler):
    """Create scaled inputs and targets, plus run-local forecast timestamps."""
    inputs, targets, metadata = [], [], []
    for path, frame, starts in recordings:
        values = scaler.transform(frame.loc[:, list(SENSORS)].to_numpy(dtype=np.float64))
        times = frame["Time"].to_numpy()
        target_starts = starts + HISTORY
        target_ends = target_starts + HORIZON - 1
        inputs.append(values[starts[:, None] + np.arange(HISTORY)])
        targets.append(values[target_starts[:, None] + np.arange(HORIZON)])
        metadata.append(pd.DataFrame({
            "run_id": path.stem,
            "target_start_s": target_starts,
            "target_end_s": target_ends,
            "target_start_time": times[target_starts],
            "detection_time": times[target_ends],
        }))

    windows = Windows(np.concatenate(inputs), np.concatenate(targets), pd.concat(metadata, ignore_index=True))
    if len(windows.X) == 0:
        raise ValueError("No complete windows were found for this split.")
    return windows


# Call once per operating point before defining or training your two models.
def prepare_operating_point(op_folder):
    """Load one operating point from the distributed dataset."""
    measurements = Path(op_folder) / "measurements"
    normal_paths = sorted(measurements.glob("train_normal_experiment_*.csv"))
    anomaly_paths = sorted(measurements.glob("test_anormal_experiment_*.csv"))
    if not normal_paths or not anomaly_paths:
        raise FileNotFoundError(f"Expected normal and anomalous CSVs in {measurements}")

    train, normal_test = [], []
    for path in normal_paths:
        frame = load_recording(path)
        train_starts, test_starts = split_normal_starts(len(frame))
        train.append((path, frame, train_starts))
        normal_test.append((path, frame, test_starts))

    anomalous_test = []
    for path in anomaly_paths:
        frame = load_recording(path)
        anomalous_test.append((path, frame, window_starts(len(frame))))

    scaler = fit_training_scaler(train)
    return PreparedData(
        train=build_windows(train, scaler),
        normal_test=build_windows(normal_test, scaler),
        anomalous_test=build_windows(anomalous_test, scaler),
        scaler=scaler,
    )


# Call after predicting on normal_test or anomalous_test.
def score_forecasts(windows, scaled_forecasts, scaler):
    """Return one mean absolute residual per segment and sensor in original units."""
    forecasts = np.asarray(scaled_forecasts, dtype=np.float64)
    if forecasts.shape != windows.y.shape or not np.isfinite(forecasts).all():
        raise ValueError(f"Expected finite forecasts with shape {windows.y.shape}.")
    observed = scaler.inverse_transform(windows.y)
    predicted = scaler.inverse_transform(forecasts)
    return np.abs(observed - predicted).mean(axis=1)


# Call with normal test scores when you report forecast accuracy.
def forecast_mae(normal_test_scores):
    """Mean forecast error for each sensor across normal test target samples."""
    return pd.Series(normal_test_scores.mean(axis=0), index=SENSORS, name="MAE")


# Call once per model using its normal test scores.
def fit_thresholds(normal_test_scores):
    """Estimate one static 99.9th-percentile cutoff per sensor for one model."""
    return pd.Series(np.quantile(normal_test_scores, THRESHOLD_QUANTILE, axis=0), index=SENSORS, name="threshold")


# Call with anomalous test scores and the thresholds from fit_thresholds.
def make_detections(windows, scores, thresholds):
    """Return one row per scored segment, including sensor-level evidence."""
    thresholds = thresholds.loc[list(SENSORS)].to_numpy(dtype=np.float64)
    if scores.shape != (len(windows.segments), len(SENSORS)):
        raise ValueError("Expected one score per window and sensor.")
    flags = scores > thresholds
    result = windows.segments.copy()
    result["detected"] = flags.any(axis=1)

    for index, sensor in enumerate(SENSORS):
        result[f"{sensor}_score"] = scores[:, index]
        result[f"{sensor}_threshold"] = thresholds[index]
        result[f"{sensor}_flag"] = flags[:, index]

    return result
