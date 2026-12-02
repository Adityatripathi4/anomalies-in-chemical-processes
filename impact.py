# How much each sensor moved during each anomaly.
# The answer to "show how the sensors were affected", in one number per
# sensor and anomaly: the change in level during the anomaly, measured in
# standard deviations of that sensor in the normal run.

import pandas as pd
import streamlit as st

from anomaly_annotations import SENSORS
from data import ANOMALOUS_RUN, NORMAL_RUN, load_events, load_run, run_path

CONTEXT = pd.Timedelta("5min")


@st.cache_data
def impact_matrix(op):
    """One row per anomaly, one column per sensor, in standard deviations."""
    normal = load_run(run_path(op, NORMAL_RUN))
    anomalous = load_run(run_path(op, ANOMALOUS_RUN))
    events = load_events(op)
    events = events[events["confirmed"]]

    spread = normal[SENSORS].std().replace(0, 1.0)

    rows, labels = [], []
    for event_id, group in events.groupby("event_id"):
        start, end = group["start"].min(), group["end"].max()
        before = anomalous.loc[anomalous["offset"].between(start - CONTEXT, start), SENSORS].mean()
        if before.isna().all():
            # an anomaly that starts at the very beginning of the run has no
            # "before", so the normal run stands in for it
            before = normal[SENSORS].mean()
        window = anomalous.loc[anomalous["offset"].between(start, end), SENSORS]
        # the furthest the sensor got from where it started, keeping the sign.
        # the mean would hide a spike that returns within the anomaly, and
        # several of the annotated events are exactly that
        deviation = window.sub(before)
        peak = deviation.apply(lambda column: column.loc[column.abs().idxmax()]
                               if column.notna().any() else 0.0)
        rows.append((peak / spread).to_dict())
        labels.append(event_id)

    frame = pd.DataFrame(rows, index=labels)
    return frame.reindex(columns=SENSORS)


@st.cache_data
def headline(op):
    """The few numbers that go at the top of the page."""
    events = load_events(op)
    confirmed = events[events["confirmed"]]
    anomalous = load_run(run_path(op, ANOMALOUS_RUN))

    inside = pd.Series(False, index=anomalous.index)
    for _, part in confirmed.iterrows():
        inside |= anomalous["offset"].between(part["start"], part["end"])

    matrix = impact_matrix(op).abs()
    worst_sensor, worst_value = "-", 0.0
    if len(matrix):
        totals = matrix.max()
        worst_sensor = totals.idxmax()
        worst_value = float(totals.max())

    longest = confirmed.groupby("event_id")["duration_s"].sum()

    return {
        "events": int(confirmed["event_id"].nunique()),
        "unconfirmed": int(events[~events["confirmed"]]["event_id"].nunique()),
        "intervals": int(len(confirmed)),
        "share": float(inside.mean()),
        "worst_sensor": worst_sensor,
        "worst_value": worst_value,
        "longest_min": float(longest.max() / 60) if len(longest) else 0.0,
        "reacting": int((matrix.max() > 2).sum()) if len(matrix) else 0,
    }
