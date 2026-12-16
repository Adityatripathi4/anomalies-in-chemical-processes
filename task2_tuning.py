# Choosing hyperparameters using the training windows only.
#
# The normal test split is kept for MAE and thresholds, so the choices here
# come from cross-validation inside data.train. Each normal run's training
# windows are cut into K consecutive blocks in time order, and fold k holds
# out block k of every run. Windows are 210 s long and start 30 s apart, so a
# training window can share readings with a held-out one; any training window
# that overlaps a held-out window is dropped from that fold ("purged").
#
# Selection score: each sensor's MAE divided by how much that sensor
# typically moves in 30 s (the error of repeating the last reading, over all
# training windows), averaged over the 11 sensors. Every sensor gets its own
# threshold later, so every sensor should count equally here, whether it is
# a noisy flow or a smooth temperature. Below 1 means better than persistence.

import itertools

import numpy as np
import pandas as pd

from task2_models import RidgeForecaster
from task2_starter import HISTORY, HORIZON, SENSORS

N_FOLDS = 5


def purged_folds(segments, n_folds=N_FOLDS):
    """List of (train_index, val_index) pairs over the training windows."""
    fold_of = np.empty(len(segments), dtype=int)
    for _, rows in segments.groupby("run_id").groups.items():
        rows = np.asarray(sorted(rows, key=lambda r: segments.at[r, "target_start_s"]))
        for k, chunk in enumerate(np.array_split(rows, n_folds)):
            fold_of[chunk] = k

    starts = segments["target_start_s"].to_numpy() - HISTORY
    runs = segments["run_id"].to_numpy()
    span = HISTORY + HORIZON
    folds = []
    for k in range(n_folds):
        val = np.flatnonzero(fold_of == k)
        keep = []
        for i in np.flatnonzero(fold_of != k):
            same_run = val[runs[val] == runs[i]]
            if not np.any(np.abs(starts[same_run] - starts[i]) < span):
                keep.append(i)
        folds.append((np.asarray(keep), val))
    return folds


def sensor_scale(train):
    """How much each sensor moves in 30 s: the persistence MAE per sensor."""
    return np.abs(train.X[:, -1:, :] - train.y).mean(axis=(0, 1))


def balanced_mae(sensor_mae, scale):
    return float(np.mean(sensor_mae / scale))


def tune_ridge(train, alphas=(100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 1e6), pools=(5, 10, 15, 30, 60)):
    """For each pool size, pick the best penalty for each sensor separately,
    then pick the pool size with the best balanced score. Returns the chosen
    settings and a table of the cross-validated MAE for every combination."""
    folds = purged_folds(train.segments)
    scale = sensor_scale(train)
    rows = []
    for pool, alpha in itertools.product(pools, alphas):
        sensor_mae = []
        for fit_idx, val_idx in folds:
            model = RidgeForecaster(alpha=alpha, pool=pool).fit(train.X[fit_idx], train.y[fit_idx])
            sensor_mae.append(np.abs(model.predict(train.X[val_idx]) - train.y[val_idx]).mean(axis=(0, 1)))
        sensor_mae = np.mean(sensor_mae, axis=0)
        rows.append({"pool": pool, "alpha": alpha, "cv_score": balanced_mae(sensor_mae, scale),
                     **{f"cv_{s}": v / scale[i] for i, (s, v) in enumerate(zip(SENSORS, sensor_mae))}})
    table = pd.DataFrame(rows)

    best = None
    for pool, part in table.groupby("pool"):
        per_sensor = part[[f"cv_{s}" for s in SENSORS]]
        chosen = [float(part["alpha"].iloc[i]) for i in per_sensor.to_numpy().argmin(axis=0)]
        score = float(per_sensor.min(axis=0).mean())
        if best is None or score < best["cv_score"]:
            best = {"pool": int(pool), "alpha": chosen, "cv_score": score}
    return best, table


def tune_neural(train, model_class, grid, max_epochs=200, eval_every=10, seed=0):
    """For each setting, train on every fold, average the validation curves,
    and keep the epoch with the lowest mean validation score."""
    folds = purged_folds(train.segments)
    scale = sensor_scale(train)
    rows = []
    for settings in grid:
        curves = []
        for fit_idx, val_idx in folds:
            model = model_class(epochs=max_epochs, seed=seed, **settings)
            model.fit(train.X[fit_idx], train.y[fit_idx], train.X[val_idx], train.y[val_idx], eval_every)
            curves.append([balanced_mae(mae, scale) for _, mae in model.val_history])
        epochs = [epoch for epoch, _ in model.val_history]
        curves = np.asarray(curves)
        best = int(np.argmin(curves.mean(axis=0)))
        rows.append({**settings, "epochs": epochs[best], "cv_score": curves.mean(axis=0)[best],
                     "cv_sd": curves[:, best].std(),
                     "curve": dict(zip(epochs, np.round(curves.mean(axis=0), 4)))})
    return rows
