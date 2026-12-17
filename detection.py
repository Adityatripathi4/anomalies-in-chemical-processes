# Task 2 in the dashboard: which events each forecasting model detects, and
# when.
#
# Everything here is read from what task2_run.py saved in results/task2/<OP>/,
# so the dashboard itself never trains a model and needs no torch. app.py
# places these pieces on the page.
#
#   numbers      the headline scores for the strip at the top
#   timeline     the expert annotation and both models on one time axis,
#                with one sensor drawn above it (slide 2 of the task)
#   evidence     which sensors pushed one segment over their thresholds
#   forecast     the 180 s the models saw, their 30 s forecast, and what
#                was measured
#   alarms       which sensors raise the alarms, inside and outside events
#   tables       events caught, forecast accuracy and settings, all OPs
#
# Model C, a Transformer, was added after A and B as an extra comparison.
# task2_transformer.py writes it to results/task2/<OP>/transformer/; where
# that folder is missing, the dashboard shows Models A and B only.

import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from anomaly_annotations import OPS, SENSORS
from data import ANOMALOUS_RUN, DAY
from palette import ANOMALY, EDGE, MODEL_A, MODEL_B, MODEL_C, MUTED, SIGNAL

RESULTS_DIR = "results/task2"
MODELS = {"Model A": "LSTM", "Model B": "TCN", "Model C": "Transformer"}
COLOURS = {"Model A": MODEL_A, "Model B": MODEL_B, "Model C": MODEL_C}
FILES = {"Model A": "model_a", "Model B": "model_b", "Persistence": "persistence"}
SETTING_NAMES = {"hidden": "units / channels", "pool": "history step (s)",
                 "use_level": "also sees scaled readings", "epochs": "epochs"}


# ------------------------------------------------------------------ loading

def results_ready(op):
    return os.path.exists(f"{RESULTS_DIR}/{op}/detection_metrics.csv")


@st.cache_data
def load_results(op):
    folder = f"{RESULTS_DIR}/{op}"
    detections = {}
    for name, key in FILES.items():
        frame = pd.read_csv(f"{folder}/detections_{key}.csv",
                            dtype={"run_id": str, "target_start_time": str, "detection_time": str})
        if "truth_confirmed" not in frame:
            frame["truth_confirmed"] = frame["truth"]
        detections[name] = frame
    res = {
        "detections": detections,
        "metrics": pd.read_csv(f"{folder}/detection_metrics.csv"),
        "events": pd.read_csv(f"{folder}/events.csv", dtype={"first_detection": str}),
        "mae": pd.read_csv(f"{folder}/forecast_mae.csv", index_col="sensor"),
        "thresholds": pd.read_csv(f"{folder}/thresholds.csv", index_col="sensor"),
        "settings": json.load(open(f"{folder}/settings.json")),
        "tuning": {name: pd.read_csv(f"{folder}/tuning_{FILES[name]}.csv")
                   for name in ("Model A", "Model B") if os.path.exists(f"{folder}/tuning_{FILES[name]}.csv")},
    }
    extra = f"{folder}/transformer"
    if os.path.exists(f"{extra}/detection_metrics.csv"):
        frame = pd.read_csv(f"{extra}/detections_model_c.csv",
                            dtype={"run_id": str, "target_start_time": str, "detection_time": str})
        if "truth_confirmed" not in frame:
            frame["truth_confirmed"] = frame["truth"]
        detections["Model C"] = frame
        res["metrics"] = pd.concat([res["metrics"], pd.read_csv(f"{extra}/detection_metrics.csv")],
                                   ignore_index=True)
        res["events"] = pd.concat([res["events"], pd.read_csv(f"{extra}/events.csv",
                                                              dtype={"first_detection": str})], ignore_index=True)
        res["mae"] = res["mae"].join(pd.read_csv(f"{extra}/forecast_mae.csv", index_col="sensor"))
        res["thresholds"] = res["thresholds"].join(pd.read_csv(f"{extra}/thresholds.csv", index_col="sensor"))
        res["settings"]["model_c"] = json.load(open(f"{extra}/settings.json"))["model_c"]
        if os.path.exists(f"{extra}/tuning_model_c.csv"):
            res["tuning"]["Model C"] = pd.read_csv(f"{extra}/tuning_model_c.csv")
    res["models"] = [m for m in MODELS if m in detections]
    return res


@st.cache_data
def load_forecasts(op):
    with np.load(f"{RESULTS_DIR}/{op}/forecasts.npz") as saved:
        forecasts = {key: saved[key] for key in saved.files}
    extra = f"{RESULTS_DIR}/{op}/transformer/forecasts_model_c.npz"
    if os.path.exists(extra):
        with np.load(extra) as saved:
            forecasts.update({key: saved[key] for key in saved.files})
    return forecasts


@st.cache_data
def load_truth(op):
    """The annotated intervals as task2_evaluate reads them for scoring."""
    from task2_evaluate import load_events
    return load_events(f"batch_distillation_dataset/{op}", ANOMALOUS_RUN.replace(".csv", ""))


# ------------------------------------------------------------------ helpers

def short_id(event_id):
    return ", ".join(part.strip()[-4:] for part in str(event_id).split(","))


def metric_row(metrics, model, truth_label):
    rows = metrics[(metrics["model"] == model) & (metrics["ground_truth"] == truth_label)]
    return rows.iloc[0]


def flag_everything_f1(row):
    positives = row["tp"] + row["fn"]
    share = positives / (row["tp"] + row["fp"] + row["fn"] + row["tn"])
    return 2 * share / (1 + share) if positives else 0.0


def event_summary(events, model, only_confirmed):
    """One row per annotated event (all its intervals together) for one model."""
    part = events[events["model"] == model].copy()
    if only_confirmed:
        part = part[part["confirmed"]]
    part = part[part["segments_in_event"] > 0]
    rows = []
    for event_id, group in part.groupby("event_id", sort=False):
        caught = group[group["detected"] == True]  # noqa: E712 (column may hold NaN)
        first = caught.sort_values("first_detection").iloc[0] if len(caught) else None
        rows.append({"event_id": event_id, "intervals": len(group), "caught": len(caught),
                     "first_detection": first["first_detection"] if first is not None else "",
                     "delay_s": first["delay_s"] if first is not None else np.nan,
                     "start": group["event_start"].min()})
    return pd.DataFrame(rows, columns=["event_id", "intervals", "caught", "first_detection",
                                       "delay_s", "start"])


def event_spans(truth):
    """One row per annotated event, from its first interval to its last."""
    return truth.groupby("event_id", sort=False).agg(
        start=("start", "min"), end=("end", "max"), intervals=("start", "size"),
        confirmed=("confirmed", "first"), perturbation=("perturbation", "first"))


def clicked_point(state):
    """The customdata of the last clicked point, or None."""
    if not state:
        return None
    selection = state.get("selection") if hasattr(state, "get") else getattr(state, "selection", None)
    points = (selection or {}).get("points") or []
    if not points:
        return None
    value = points[-1].get("customdata")
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return value


def numbers(res, truth_label):
    """Scores per model and per event for the chosen ground truth."""
    rows = {m: metric_row(res["metrics"], m, truth_label) for m in res["models"] + ["Persistence"]}
    events = {m: event_summary(res["events"], m, truth_label == "confirmed only") for m in res["models"]}
    return rows, events


def models_in(detections):
    """The trained models (not the persistence reference), in A, B, C order."""
    return [m for m in MODELS if m in detections]


def containing_events(truth, segment):
    """The annotated intervals the segment's last reading falls inside."""
    end = segment["target_end_s"]
    return truth[(truth["start_s"] <= end) & (truth["end_s"] >= end)]


def describe_segment(detections, index, truth):
    """One line for a segment: its time, who flagged it, and where it ends."""
    a = detections["Model A"].loc[index]
    who = "+".join(m[-1] for m in models_in(detections) if detections[m].loc[index, "detected"]) or "not flagged"
    if who != "not flagged":
        who = "flagged by " + who
    inside = containing_events(truth, a)
    where = ("in " + ", ".join(dict.fromkeys(short_id(e) for e in inside["event_id"]))
             if len(inside) else "outside events")
    return a["target_start_time"][-8:] + "-" + a["detection_time"][-8:] + " · " + who + " · " + where


def score_ratios(rows):
    """Segment score divided by threshold, per sensor and model."""
    return pd.DataFrame({model: [row[s + "_score"] / row[s + "_threshold"] for s in SENSORS]
                         for model, row in rows.items()}, index=SENSORS)


def tidy(fig, height, compact):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=10 if compact else 12))
    return fig


# ------------------------------------------------------------------ figures

def timeline_figure(run, truth, detections, sensor, truth_column, chosen, window=None,
                    height=430, compact=False):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.5, 0.5])
    fig.add_trace(go.Scattergl(x=run["clock"], y=run[sensor], mode="lines",
                               line=dict(color=SIGNAL, width=1.2), name=sensor, showlegend=False,
                               hovertemplate=sensor + " %{y:.3f}<br>%{x|%H:%M:%S}<extra></extra>"),
                  row=1, col=1)

    shapes = []
    for _, event in truth.iterrows():
        x0, x1 = DAY + event["start"], DAY + event["end"]
        for axis in ("y", "y2"):
            shapes.append(dict(type="rect", xref="x", yref=f"{axis} domain", x0=x0, x1=x1, y0=0, y1=1,
                               fillcolor=ANOMALY, opacity=0.18 if event["confirmed"] else 0.07,
                               line_width=0, layer="below"))
    if chosen is not None:
        segment = detections["Model A"].loc[chosen]
        x0 = run["clock"].iloc[int(segment["target_start_s"])]
        x1 = run["clock"].iloc[int(segment["target_end_s"])]
        for axis in ("y", "y2"):
            shapes.append(dict(type="rect", xref="x", yref=f"{axis} domain", x0=x0, x1=x1, y0=0, y1=1,
                               fillcolor="rgba(0,0,0,0)", line=dict(color=MUTED, width=1.5, dash="dot")))
    fig.update_layout(shapes=shapes)

    shown = models_in(detections)
    lanes = {"Expert annotation": len(shown) + 1, **{m: len(shown) - i for i, m in enumerate(shown)}}
    for _, event in truth.sort_values("confirmed").iterrows():
        fig.add_trace(go.Scatter(
            x=[DAY + event["start"], DAY + event["end"]], y=[lanes["Expert annotation"]] * 2,
            mode="lines", line=dict(color=ANOMALY, width=10 if compact else 12),
            opacity=1.0 if event["confirmed"] else 0.4, showlegend=False,
            hovertemplate=short_id(event["event_id"]) + (" (not confirmed)" if not event["confirmed"] else "")
            + "<br>" + str(event["perturbation"])[:90] + "<extra></extra>"),
            row=2, col=1)

    for model, frame in detections.items():
        if model not in MODELS:
            continue
        hits = frame[frame["detected"]]
        x = run["clock"].iloc[hits["target_end_s"].astype(int).to_numpy()].to_numpy()
        fired = hits[[s + "_flag" for s in SENSORS]].to_numpy()
        names = [", ".join(s for s, f in zip(SENSORS, row) if f) for row in fired]
        inside = hits[truth_column].to_numpy().astype(bool)
        fig.add_trace(go.Scatter(
            x=x, y=[lanes[model]] * len(hits), mode="markers",
            marker=dict(size=8 if compact else 9, color=np.where(inside, COLOURS[model], "rgba(0,0,0,0)"),
                        line=dict(color=COLOURS[model], width=1.6)),
            customdata=hits.index.to_numpy(), text=names, showlegend=False,
            hovertemplate=model + " (" + MODELS[model] + ")<br>flagged at %{x|%H:%M:%S}"
                          "<br>sensors: %{text}<extra>click for details</extra>"),
            row=2, col=1)

    labels = (["Expert"] + [m[-1] + " · " + MODELS[m] for m in shown] if compact
              else ["Expert annotation"] + [m + " · " + MODELS[m] for m in shown])
    fig.update_yaxes(title_text=None if compact else sensor, showgrid=True, gridcolor=EDGE,
                     automargin=True, nticks=4 if compact else None, row=1, col=1)
    fig.update_yaxes(tickvals=list(lanes.values()), ticktext=labels,
                     range=[0.4, len(shown) + 1.6], showgrid=False, automargin=True, fixedrange=True, row=2, col=1)
    fig.update_xaxes(tickformat="%H:%M", showgrid=False, row=2, col=1)
    if window is not None:
        fig.update_xaxes(range=list(window), row=1, col=1)
        fig.update_xaxes(range=list(window), row=2, col=1)
        shown = run[(run["clock"] >= window[0]) & (run["clock"] <= window[1])][sensor]
        if len(shown):
            pad = float(shown.max() - shown.min()) * 0.08 or 1.0
            fig.update_yaxes(range=[float(shown.min()) - pad, float(shown.max()) + pad], row=1, col=1)
    fig.update_layout(margin=dict(l=0, r=0, t=4, b=0), hovermode="closest",
                      dragmode="zoom", clickmode="event+select")
    return tidy(fig, height, compact)


def evidence_figure(rows, height=360, compact=False, top=None):
    """Score / threshold for every sensor (or the `top` highest) and both models."""
    ratios = score_ratios(rows)
    order = ratios.max(axis=1).sort_values().index
    if top:
        order = order[-top:]
    fig = go.Figure()
    for model, row in rows.items():
        values = ratios.loc[order, model]
        fig.add_trace(go.Bar(
            y=list(order), x=values, orientation="h",
            name=(model[-1] + " · " if compact else model + " · ") + MODELS[model],
            marker_color=COLOURS[model],
            customdata=np.stack([[row[s + "_score"] for s in order], [row[s + "_threshold"] for s in order]], axis=1),
            hovertemplate="%{y}: score %{customdata[0]:.4g}, threshold %{customdata[1]:.4g}"
                          "<br>%{x:.2f} × threshold<extra>" + model + "</extra>"))
    fig.add_vline(x=1, line=dict(color=ANOMALY, width=2, dash="dash"))
    top_value = max(1.5, float(ratios.loc[order].max().max()) * 1.08)
    fig.update_layout(barmode="group", margin=dict(l=0, r=6, t=4, b=0),
                      xaxis=dict(title=None if compact else "segment score ÷ threshold (over 1 = flagged)",
                                 type="log" if top_value > 20 else "linear",
                                 range=None if top_value > 20 else [0, top_value],
                                 showgrid=True, gridcolor=EDGE, automargin=True),
                      yaxis=dict(automargin=True),
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0))
    return tidy(fig, height, compact)


def forecast_figure(run, segment, forecasts, index, sensor, height=360, compact=False):
    """The 180 s the models saw, the 30 s they forecast, and what happened."""
    start, end = int(segment["target_start_s"]), int(segment["target_end_s"])
    column = SENSORS.index(sensor)
    history = run.iloc[max(0, start - 180):start]
    target = run.iloc[start:end + 1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["clock"], y=history[sensor], mode="lines",
                             name="history" if compact else "measured, history", showlegend=not compact,
                             line=dict(color=SIGNAL, width=1.2)))
    fig.add_trace(go.Scatter(x=target["clock"], y=target[sensor], mode="lines",
                             name="measured" if compact else "measured, forecast window",
                             line=dict(color=SIGNAL, width=2.4)))
    for model in MODELS:
        key = model.lower().replace(" ", "_") + "_anomalous"
        if key not in forecasts:
            continue
        fig.add_trace(go.Scatter(x=target["clock"], y=forecasts[key][index, :, column], mode="lines",
                                 name=(model[-1] if compact else model + " · " + MODELS[model] + " forecast"),
                                 line=dict(color=COLOURS[model], width=2, dash="dash")))
    fig.add_vrect(x0=target["clock"].iloc[0], x1=target["clock"].iloc[-1], fillcolor=MUTED,
                  opacity=0.12, line_width=0, layer="below")
    fig.update_layout(margin=dict(l=0, r=0, t=4, b=0), hovermode="x unified",
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
                      yaxis_title=None if compact else sensor)
    fig.update_xaxes(tickformat="%H:%M:%S", showgrid=False, automargin=True, nticks=4 if compact else None)
    fig.update_yaxes(showgrid=True, gridcolor=EDGE, automargin=True, nticks=5 if compact else None)
    return tidy(fig, height, compact)


def alarm_counts(frame, truth_column):
    inside = frame[truth_column].to_numpy().astype(bool)
    return pd.DataFrame({
        "inside": [int((frame[s + "_flag"].to_numpy() & inside).sum()) for s in SENSORS],
        "outside": [int((frame[s + "_flag"].to_numpy() & ~inside).sum()) for s in SENSORS],
    }, index=SENSORS)


def alarms_figure(detections, truth_column, height=360, compact=False):
    """How often each sensor went over its threshold, per model: solid inside
    an annotated event, hatched outside (a potential false alarm)."""
    counts = {m: alarm_counts(detections[m], truth_column) for m in models_in(detections)}
    total = sum(c.sum(axis=1) for c in counts.values())
    order = total[total > 0].sort_values().index
    fig = go.Figure()
    for model in counts:
        frame = counts[model].loc[order]
        tag = model[-1] + " · " + MODELS[model]
        fig.add_trace(go.Bar(y=list(order), x=frame["inside"], orientation="h", offsetgroup=model,
                             name=tag + " inside", marker_color=COLOURS[model],
                             hovertemplate="%{y}: %{x} segments inside events<extra>" + tag + "</extra>"))
        fig.add_trace(go.Bar(y=list(order), x=frame["outside"], base=frame["inside"], orientation="h",
                             offsetgroup=model, name=tag + " outside", marker_color=COLOURS[model],
                             marker_pattern_shape="/", opacity=0.45,
                             hovertemplate="%{y}: %{x} segments outside events<extra>" + tag + "</extra>"))
    fig.update_layout(barmode="group", margin=dict(l=0, r=6, t=4, b=0),
                      xaxis=dict(title=None if compact else "flagged segments (solid inside an event, "
                                 "hatched outside)", showgrid=True, gridcolor=EDGE, automargin=True),
                      yaxis=dict(automargin=True), showlegend=not compact,
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0))
    return tidy(fig, height, compact)


# ------------------------------------------------------------------ tables

def events_table(res, truth, truth_label):
    """One row per annotated event: what happened and how each model did."""
    spans = event_spans(truth).reset_index()
    table = pd.DataFrame({
        "Event": spans["event_id"].map(short_id),
        "What happened": spans["perturbation"].fillna("").str.slice(0, 60),
        "Intervals": spans["intervals"],
        "From": spans["start"].map(lambda t: str(t).split()[-1]),
        "To": spans["end"].map(lambda t: str(t).split()[-1]),
    })
    _, summaries = numbers(res, truth_label)

    def outcome(summary, event_id):
        if event_id not in summary.index:
            return "cannot be scored"
        row = summary.loc[event_id]
        if not row["caught"]:
            return f"missed (0 of {row['intervals']} scorable)" if row["intervals"] > 1 else "missed"
        text = f"{row['caught']} of {row['intervals']} scorable" if row["intervals"] > 1 else "caught"
        return text + f" · first {row['first_detection']} (+{int(row['delay_s'])} s)"

    for model in res["models"]:
        summary = summaries[model].set_index("event_id")
        table[model[-1] + " · " + MODELS[model]] = spans["event_id"].map(lambda e: outcome(summary, e))
    return table


EVENTS_NOTE = ("A · LSTM, B · TCN and C · Transformer: how many of the event's intervals the model flagged, its first "
               "flag, and how long after the start of the interval that flag falls in. An interval is scorable when "
               "at least one segment ends inside it; very short intervals and ones in the last seconds "
               "of the run are not. Segments end every 30 s, so the earliest possible flag comes up to "
               "30 s after an event begins.")


def show_accuracy(res, op, forecasts):
    """Forecast error on the normal test windows (MAE, and RMSE, which
    weighs large misses more), the thresholds, and the chosen settings."""
    mae, limits = res["mae"], res["thresholds"]
    rows = list(SENSORS)
    accuracy = pd.DataFrame({"Sensor": SENSORS})
    names = {m: f"{m} · {MODELS[m]}" for m in res["models"]} | {"Persistence": "Persistence (reference)"}
    help_text = {}
    for measure in ("MAE", "RMSE"):
        for model, tag in [(m, m[-1]) for m in res["models"]] + [("Persistence", "pers.")]:
            column = f"{measure} {tag}"
            accuracy[column] = mae.loc[rows, f"{measure} {model}"].to_numpy()
            help_text[column] = f"{measure} of {names[model]} on the normal test windows"
    for model in res["models"]:
        column = f"Threshold {model[-1]}"
        accuracy[column] = limits.loc[rows, model].to_numpy()
        help_text[column] = f"99.9th percentile of {names[model]}'s normal test segment scores"
    st.dataframe(accuracy, hide_index=True, width="stretch", height=35 * (len(accuracy) + 1) + 3,
                 column_config={c: st.column_config.NumberColumn(format="%.4g", help=help_text[c])
                                for c in accuracy.columns if c != "Sensor"})
    n_normal = len(forecasts["normal_observed"])
    ratio = {m: float((mae.loc[rows, f"RMSE {m}"] / mae.loc[rows, "RMSE Persistence"]).mean())
             for m in res["models"]}
    st.caption(f"Forecast error on the {n_normal} normal test windows of {op}, in each sensor's own units "
               "(temperatures in °C). MAE is the mean absolute error; RMSE, the root mean squared error, "
               "weighs large misses more, so RMSE well above MAE means a few big errors. A, B and C are "
               "the models; persistence repeats the last reading and is a reference only. RMSE relative "
               "to persistence, averaged over the sensors: "
               + ", ".join(f"{m[-1]} {v:.2f}" for m, v in ratio.items()) + " (below 1 is better). "
               f"With {n_normal} normal test segments, the 99.9th percentile threshold is in practice the "
               "largest normal score.")
    settings = res["settings"]
    cols = st.columns(len(res["models"]))
    for col, model in zip(cols, res["models"]):
        key = model.lower().replace(" ", "_")
        chosen = settings[key]
        col.markdown(f"**{model} · {MODELS[model]}**")
        col.dataframe(pd.DataFrame({"Setting": [SETTING_NAMES.get(k, k) for k in chosen],
                                    "Value": [str(v) for v in chosen.values()]}),
                      hide_index=True, width="stretch")
        tuning = res["tuning"].get(model)
        if tuning is not None and len(tuning):
            score = "cv_score" if "cv_score" in tuning else tuning.columns[-1]
            col.caption(f"Chosen by purged 5-fold cross-validation on the training windows: "
                        f"score {tuning[score].min():.3f} (range {tuning[score].min():.3f}-"
                        f"{tuning[score].max():.3f} over {len(tuning)} settings; below 1 beats "
                        "repeating the last reading).")


def overview_table():
    overview = []
    for each in OPS:
        if not results_ready(each):
            overview.append({"Operating point": each})
            continue
        other = load_results(each)
        rows, summaries = numbers(other, "all annotated")
        row_a = rows["Model A"]
        entry = {"Operating point": each}
        for model in other["models"]:
            entry[f"F1 {model[-1]} · {MODELS[model]}"] = rows[model]["f1"]
        entry["F1 flag everything"] = flag_everything_f1(row_a)
        for model in other["models"]:
            entry[f"Recall {model[-1]}"] = rows[model]["recall"]
        for model in other["models"]:
            entry[f"False alarms {model[-1]}"] = int(rows[model]["fp"])
        for model in other["models"]:
            ev = summaries[model]
            entry[f"Events caught {model[-1]}"] = f"{(ev['caught'] > 0).sum()} of {len(ev)}"
        entry["Segments in events"] = (f"{int(row_a['tp'] + row_a['fn'])} of "
                                       f"{int(row_a['tp'] + row_a['fp'] + row_a['fn'] + row_a['tn'])}")
        overview.append(entry)
    return pd.DataFrame(overview)


OVERVIEW_FORMAT = {c: st.column_config.NumberColumn(format="%.2f")
                   for c in ["F1 flag everything"] + [f"F1 {m[-1]} · {n}" for m, n in MODELS.items()]
                   + [f"Recall {m[-1]}" for m in MODELS]}
