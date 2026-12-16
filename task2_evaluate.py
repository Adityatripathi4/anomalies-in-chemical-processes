# Comparing detections with the expert annotations (Task 2, slide 8).
#
# Every scored 30 s segment gets two labels:
#   ground truth  1 if its final reading falls inside an annotated event
#   prediction    1 if any sensor score exceeds that sensor's threshold
# Times are handled as seconds since the start of the run, because the CSVs
# hold one row per second. Annotation clock times are converted the same way.
#
# By default every annotated event counts, confirmed or not. Some runs (OP29)
# also have events with class "Anomaly" rather than "ConfirmedAnomaly";
# the metrics are reported both ways.

import numpy as np
import pandas as pd
import yaml

from anomaly_annotations import as_list, get_sensors
from task2_starter import SENSORS, load_recording


def clock_seconds(text):
    return pd.to_timedelta(text).total_seconds()


def _clock(value):
    """An annotation time as a Timedelta. Quoted times arrive as text;
    YAML reads an unquoted 10:20:30 as a number of seconds."""
    if isinstance(value, (int, float)):
        return pd.Timedelta(seconds=value)
    return pd.Timedelta(str(value))


def entry_intervals(entry):
    """The (start, end) pairs of one YAML entry, paired in the order given.
    A pair whose end is not after its start is a typo in the file and is
    dropped (OP17 has two, OP18 one). Pairing in order matters: sorting the
    begin and end lists separately mis-pairs OP17's valve intervals."""
    begins, ends = as_list(entry.get("hasBeginning")), as_list(entry.get("hasEnd"))
    pairs = []
    for begin, end in zip(begins, ends):
        begin, end = _clock(begin), _clock(end)
        if end > begin:
            pairs.append((begin, end))
    return pairs


def _observed(entry):
    """Description and sensor of an event that has an observation instead
    of a perturbation (class "Anomaly" in OP29)."""
    observation = (entry.get("wasOriginatedBy") or {}).get("Observation") or {}
    sensor = ((observation.get("madeBySensor") or {}).get("Sensor") or {}).get("id")
    return observation.get("label") or "", [sensor] if sensor else []


def load_events(op_folder, run_id):
    """Annotated intervals of one anomalous run, one row per interval, in
    seconds since the run's start.

    Every YAML entry is read. An event listed once per affected sensor
    repeats the same interval, so identical intervals are merged. An event
    listed several times with different intervals keeps all of them (OP29's
    A002 has four; the Task 1 loader keeps only the first). Different events
    that share one interval exactly (OP29's A004 to A007) become one row.
    Intervals are paired in the order the file lists them (entry_intervals).
    """
    frame = load_recording(f"{op_folder}/measurements/{run_id}.csv")
    run_start = clock_seconds(frame["Time"].iloc[0])
    data = yaml.safe_load(open(f"{op_folder}/annotations/{run_id}.yaml"))

    rows = []
    for entry in data.get("anomalies", []):
        label, sensors = _observed(entry)
        description = entry.get("Perturbation") or label
        for start, end in entry_intervals(entry):
            rows.append({"event_id": entry["id"], "start": start, "end": end,
                         "status": entry.get("class") or "Anomaly",
                         "confirmed": entry.get("class") == "ConfirmedAnomaly",
                         "perturbation": description,
                         "sensors": get_sensors(entry) + sensors})

    def join(values):
        return ", ".join(dict.fromkeys(v for v in values if v))

    events = pd.DataFrame(rows)
    events = (events.groupby(["start", "end", "confirmed"], as_index=False, sort=True)
              .agg(event_id=("event_id", join), status=("status", "first"),
                   perturbation=("perturbation", join),
                   sensors=("sensors", lambda lists: join(s for lst in lists for s in lst))))
    events["run_id"] = run_id
    # modulo one day, in case a run passes midnight
    events["start_s"] = (events["start"].dt.total_seconds() - run_start) % 86400
    events["end_s"] = (events["end"].dt.total_seconds() - run_start) % 86400
    return events[events["start_s"] < len(frame)].reset_index(drop=True)


def label_segments(detections, events):
    """Ground truth per segment: is the final reading inside an event?"""
    truth = np.zeros(len(detections), dtype=bool)
    for _, event in events.iterrows():
        same_run = detections["run_id"].to_numpy() == event["run_id"]
        end_s = detections["target_end_s"].to_numpy()
        truth |= same_run & (end_s >= event["start_s"]) & (end_s <= event["end_s"])
    return truth


def after_event(detections, events, window_s=600):
    """Segments that end within `window_s` seconds after an annotated event
    ends. Flags here are counted as false alarms by the segment rule, but
    they are often the process still settling after the disturbance
    ("continues after event" on slide 2)."""
    near = np.zeros(len(detections), dtype=bool)
    end_s = detections["target_end_s"].to_numpy()
    for _, event in events.iterrows():
        same_run = detections["run_id"].to_numpy() == event["run_id"]
        near |= same_run & (end_s > event["end_s"]) & (end_s <= event["end_s"] + window_s)
    return near


def segment_metrics(detected, truth):
    tp = int(np.sum(detected & truth))
    fp = int(np.sum(detected & ~truth))
    fn = int(np.sum(~detected & truth))
    tn = int(np.sum(~detected & ~truth))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def event_metrics(detections, events):
    """Was each event detected, and how long after it began? A detection
    counts for an event when the flagged segment's final reading lies
    inside the annotated interval. An event that no segment ends inside
    (for example one in the last seconds of a run) cannot be scored."""
    rows = []
    for _, event in events.iterrows():
        inside = detections[(detections["run_id"] == event["run_id"])
                            & (detections["target_end_s"] >= event["start_s"])
                            & (detections["target_end_s"] <= event["end_s"])]
        hits = inside[inside["detected"]]
        first = hits.iloc[0] if len(hits) else None
        sensors = []
        if first is not None:
            sensors = [s for s in SENSORS if first[f"{s}_flag"]]
        rows.append({
            "event_id": event["event_id"],
            "confirmed": bool(event["confirmed"]),
            "event_start": str(event["start"]).split()[-1],
            "event_end": str(event["end"]).split()[-1],
            "segments_in_event": len(inside),
            "segments_flagged": len(hits),
            "detected": first is not None if len(inside) else np.nan,
            "first_detection": first["detection_time"] if first is not None else "",
            "delay_s": int(first["target_end_s"] - event["start_s"]) if first is not None else np.nan,
            "first_sensors": ", ".join(sensors),
        })
    return pd.DataFrame(rows)


def forecast_rmse(windows, scaled_forecasts, scaler):
    """Optional companion to forecast_mae: RMSE per sensor in original units
    over every normal test target sample."""
    observed = scaler.inverse_transform(windows.y)
    predicted = scaler.inverse_transform(np.asarray(scaled_forecasts, dtype=np.float64))
    return pd.Series(np.sqrt(((observed - predicted) ** 2).mean(axis=(0, 1))), index=SENSORS, name="RMSE")
