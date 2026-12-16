# Task 2 in the dashboard: which events does each forecasting model detect,
# and when?
#
# Everything here is read from what task2_run.py saved in results/task2/<OP>/,
# so the dashboard itself never trains a model and needs no torch.
#
#   timeline     the expert annotation and both models on one time axis,
#                with one sensor drawn above it (slide 2 of the task)
#   segment      click a dot: which sensors went over their thresholds, and
#                the forecasts against what was measured
#   events       which annotated events each model caught, and how fast
#   accuracy     forecast MAE, thresholds and the chosen hyperparameters
#   all OPs      the headline numbers for every operating point

import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from anomaly_annotations import OPS, SENSOR_LABELS, SENSORS
from data import ANOMALOUS_RUN, DAY, load_run, run_path
from palette import ANOMALY, EDGE, MODEL_A, MODEL_B, MUTED, SIGNAL

RESULTS_DIR = "results/task2"
MODELS = {"Model A": "LSTM", "Model B": "TCN"}
COLOURS = {"Model A": MODEL_A, "Model B": MODEL_B}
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
    return {
        "detections": detections,
        "metrics": pd.read_csv(f"{folder}/detection_metrics.csv"),
        "events": pd.read_csv(f"{folder}/events.csv", dtype={"first_detection": str}),
        "mae": pd.read_csv(f"{folder}/forecast_mae.csv", index_col="sensor"),
        "thresholds": pd.read_csv(f"{folder}/thresholds.csv", index_col="sensor"),
        "settings": json.load(open(f"{folder}/settings.json")),
        "tuning": {name: pd.read_csv(f"{folder}/tuning_{FILES[name]}.csv")
                   for name in MODELS if os.path.exists(f"{folder}/tuning_{FILES[name]}.csv")},
    }


@st.cache_data
def load_forecasts(op):
    with np.load(f"{RESULTS_DIR}/{op}/forecasts.npz") as saved:
        return {key: saved[key] for key in saved.files}


@st.cache_data
def load_truth(op):
    """The annotated intervals as task2_evaluate reads them for scoring."""
    from task2_evaluate import load_events
    return load_events(f"batch_distillation_dataset/{op}", ANOMALOUS_RUN.replace(".csv", ""))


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
    return pd.DataFrame(rows)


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


# ------------------------------------------------------------------ figures

def timeline_figure(run, truth, detections, sensor, truth_column, chosen, window=None):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.48, 0.52])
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
        segment = detections["Model A"].iloc[chosen]
        x0 = run["clock"].iloc[int(segment["target_start_s"])]
        x1 = run["clock"].iloc[int(segment["target_end_s"])]
        for axis in ("y", "y2"):
            shapes.append(dict(type="rect", xref="x", yref=f"{axis} domain", x0=x0, x1=x1, y0=0, y1=1,
                               fillcolor="rgba(0,0,0,0)", line=dict(color=MUTED, width=1.5, dash="dot")))
    fig.update_layout(shapes=shapes)

    lanes = {"Expert annotation": 3, "Model A": 2, "Model B": 1}
    for _, event in truth.sort_values("confirmed").iterrows():
        fig.add_trace(go.Scatter(
            x=[DAY + event["start"], DAY + event["end"]], y=[lanes["Expert annotation"]] * 2,
            mode="lines", line=dict(color=ANOMALY, width=12), opacity=1.0 if event["confirmed"] else 0.4,
            showlegend=False,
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
            marker=dict(size=9, color=np.where(inside, COLOURS[model], "rgba(0,0,0,0)"),
                        line=dict(color=COLOURS[model], width=1.6)),
            customdata=hits.index.to_numpy(), text=names, showlegend=False,
            hovertemplate=model + " (" + MODELS[model] + ")<br>flagged at %{x|%H:%M:%S}"
                          "<br>sensors: %{text}<extra>click for details</extra>"),
            row=2, col=1)

    fig.update_yaxes(title_text=sensor, showgrid=True, gridcolor=EDGE, automargin=True, row=1, col=1)
    fig.update_yaxes(tickvals=list(lanes.values()),
                     ticktext=["Expert annotation", "Model A · LSTM", "Model B · TCN"],
                     range=[0.4, 3.6], showgrid=False, automargin=True, fixedrange=True, row=2, col=1)
    fig.update_xaxes(tickformat="%H:%M", showgrid=False, row=2, col=1)
    if window is not None:
        fig.update_xaxes(range=list(window), row=1, col=1)
        fig.update_xaxes(range=list(window), row=2, col=1)
        shown = run[(run["clock"] >= window[0]) & (run["clock"] <= window[1])][sensor]
        if len(shown):
            pad = float(shown.max() - shown.min()) * 0.08 or 1.0
            fig.update_yaxes(range=[float(shown.min()) - pad, float(shown.max()) + pad], row=1, col=1)
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=6, b=0), hovermode="closest",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      dragmode="zoom", clickmode="event+select")
    return fig


def evidence_figure(rows):
    """Score / threshold for every sensor and both models in one segment."""
    ratios = pd.DataFrame({model: [row[s + "_score"] / row[s + "_threshold"] for s in SENSORS]
                           for model, row in rows.items()}, index=SENSORS)
    order = ratios.max(axis=1).sort_values().index
    fig = go.Figure()
    for model, row in rows.items():
        values = ratios.loc[order, model]
        fig.add_trace(go.Bar(
            y=list(order), x=values, orientation="h", name=model + " · " + MODELS[model],
            marker_color=COLOURS[model],
            customdata=np.stack([[row[s + "_score"] for s in order], [row[s + "_threshold"] for s in order]], axis=1),
            hovertemplate="%{y}: score %{customdata[0]:.4g}, threshold %{customdata[1]:.4g}"
                          "<br>%{x:.2f} × threshold<extra>" + model + "</extra>"))
    fig.add_vline(x=1, line=dict(color=ANOMALY, width=2, dash="dash"))
    top = max(1.5, float(ratios.max().max()) * 1.08)
    fig.update_layout(barmode="group", height=360, margin=dict(l=0, r=10, t=6, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="segment score ÷ threshold (over 1 = flagged)",
                                 type="log" if top > 20 else "linear",
                                 range=None if top > 20 else [0, top],
                                 showgrid=True, gridcolor=EDGE, automargin=True),
                      yaxis=dict(automargin=True), legend=dict(orientation="h", y=1.1, x=0))
    return fig


def forecast_figure(run, segment, forecasts, index, sensor):
    """The 180 s the models saw, the 30 s they forecast, and what happened."""
    start, end = int(segment["target_start_s"]), int(segment["target_end_s"])
    column = SENSORS.index(sensor)
    history = run.iloc[max(0, start - 180):start]
    target = run.iloc[start:end + 1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["clock"], y=history[sensor], mode="lines", name="measured, history",
                             line=dict(color=SIGNAL, width=1.2)))
    fig.add_trace(go.Scatter(x=target["clock"], y=target[sensor], mode="lines", name="measured, forecast window",
                             line=dict(color=SIGNAL, width=2.4)))
    for model, key in (("Model A", "model_a_anomalous"), ("Model B", "model_b_anomalous")):
        fig.add_trace(go.Scatter(x=target["clock"], y=forecasts[key][index, :, column], mode="lines",
                                 name=model + " · " + MODELS[model] + " forecast",
                                 line=dict(color=COLOURS[model], width=2, dash="dash")))
    fig.add_vrect(x0=target["clock"].iloc[0], x1=target["clock"].iloc[-1], fillcolor=MUTED,
                  opacity=0.12, line_width=0, layer="below")
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=6, b=0), hovermode="x unified",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.16, x=0), yaxis_title=sensor)
    fig.update_xaxes(tickformat="%H:%M:%S", showgrid=False, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor=EDGE, automargin=True)
    return fig


# ------------------------------------------------------------------ the view

def render(op, picked_sensor=None):
    st.title("Which events does each model detect, and when?")
    st.caption("Two forecasters, Model A (an LSTM) and Model B (a TCN), predict the next "
               "30 s of all 11 sensors from the previous 180 s. Each was trained on the "
               "normal run of this operating point only. A 30 s segment is flagged when any "
               "sensor's mean absolute forecast error is above that sensor's threshold, the "
               "99.9th percentile of the errors on the normal test windows.")

    if not results_ready(op):
        st.warning(f"No Task 2 results for {op} yet. Run `python task2_run.py {op}` first.")
        return

    res = load_results(op)
    detections = res["detections"]
    truth_all = load_truth(op)
    run = load_run(run_path(op, ANOMALOUS_RUN))
    forecasts = load_forecasts(op)

    # a new operating point starts from a clean selection
    if st.session_state.get("det_op") != op:
        st.session_state["det_op"] = op
        for key in ("det_segment", "det_sensor", "det_trace", "det_timeline", "det_last_click", "det_zoom"):
            st.session_state.pop(key, None)

    # a sensor clicked in the plant drawing becomes the sensor shown here
    if picked_sensor in SENSORS and picked_sensor != st.session_state.get("det_picked"):
        st.session_state["det_trace"] = picked_sensor
        st.session_state["det_sensor"] = picked_sensor
    st.session_state["det_picked"] = picked_sensor

    has_unconfirmed = not truth_all["confirmed"].all()
    truth_label, truth_column, truth = "all annotated", "truth", truth_all
    if has_unconfirmed:
        choice = st.segmented_control(
            "Count as anomalous", ["All annotated events", "Confirmed events only"],
            default="All annotated events", key="det_truth",
            help="Some events at this operating point have class Anomaly rather than "
                 "ConfirmedAnomaly. This choice changes the scores and which dots count "
                 "as inside an event.")
        if choice == "Confirmed events only":
            truth_label, truth_column = "confirmed only", "truth_confirmed"
            truth = truth_all[truth_all["confirmed"]]

    # headline numbers ------------------------------------------------------
    rows = {m: metric_row(res["metrics"], m, truth_label) for m in ("Model A", "Model B", "Persistence")}
    summaries = {m: event_summary(res["events"], m, truth_label == "confirmed only") for m in MODELS}
    n_events = len(summaries["Model A"])
    baseline = flag_everything_f1(rows["Model A"])

    tiles = st.columns(5)
    for tile, model in zip(tiles, MODELS):
        row = rows[model]
        tile.metric(model + " · " + MODELS[model] + " F1", f"{row['f1']:.2f}",
                    delta=f"precision {row['precision']:.2f} · recall {row['recall']:.2f}",
                    delta_color="off",
                    help="Segment-level scores. A segment counts as anomalous when its last "
                         "reading falls inside an annotated event.")
    tiles[2].metric("F1 flagging everything", f"{baseline:.2f}",
                    delta=f"persistence F1 {rows['Persistence']['f1']:.2f}", delta_color="off",
                    help="Two references. Flagging everything scores this F1 without any model; "
                         "when the annotated share of the run is large, it is hard to beat. "
                         "The second number is the same pipeline with a forecast that repeats "
                         "the last reading.")
    tiles[3].metric("Events caught · A · B",
                    f"{(summaries['Model A']['caught'] > 0).sum()} · {(summaries['Model B']['caught'] > 0).sum()}"
                    f" of {n_events}",
                    help="An event counts as caught when a flagged segment ends inside any of its "
                         "intervals. Events no segment can end inside are left out.")
    tiles[4].metric("False alarms · A · B", f"{int(rows['Model A']['fp'])} · {int(rows['Model B']['fp'])}",
                    delta=f"of {int(rows['Model A']['fp'] + rows['Model A']['tn'])} normal segments",
                    delta_color="off",
                    help="Flagged segments that end outside every annotated event. Some sit just "
                         "after an event, while the process is still settling.")

    # timeline --------------------------------------------------------------
    st.markdown("###### Detection timeline")
    flagged_any = detections["Model A"]["detected"] | detections["Model B"]["detected"]
    counts = pd.Series({s: int((detections["Model A"][s + "_flag"] | detections["Model B"][s + "_flag"]).sum())
                        for s in SENSORS})
    default_trace = picked_sensor if picked_sensor in SENSORS else counts.idxmax()
    if st.session_state.get("det_trace") not in SENSORS:
        st.session_state["det_trace"] = default_trace
    left, middle, right = st.columns([2, 2, 3])
    trace_sensor = left.selectbox("Sensor above the timeline", SENSORS, key="det_trace",
                                  format_func=lambda s: s + " - " + SENSOR_LABELS[s])
    spans = truth.groupby("event_id", sort=False).agg(start=("start", "min"), end=("end", "max"))
    zoom_options = ["Whole run"] + list(spans.index)
    if st.session_state.get("det_zoom") not in zoom_options:
        st.session_state.pop("det_zoom", None)
    zoom = middle.selectbox("Zoom to", zoom_options, key="det_zoom",
                            format_func=lambda e: e if e == "Whole run" else short_id(e) + "  ("
                            + str(spans.loc[e, "start"]).split()[-1][:5] + "-"
                            + str(spans.loc[e, "end"]).split()[-1][:5] + ")")
    window = None
    if zoom != "Whole run":
        margin = pd.Timedelta("10min")
        window = (DAY + spans.loc[zoom, "start"] - margin, DAY + spans.loc[zoom, "end"] + margin)
    right.caption("Each dot is a flagged 30 s segment, placed at its last reading. Filled: "
                  "inside an annotated event. Hollow: outside, a potential false alarm. "
                  "Orange bands are the annotated events (paler: not confirmed). "
                  "**Click a dot** to see why that segment was flagged; drag to zoom, "
                  "double-click to reset.")

    # the segment shown below: a clicked dot wins, else the selector
    choices = list(detections["Model A"].index)
    if "det_segment_pending" in st.session_state:
        st.session_state["det_segment"] = st.session_state.pop("det_segment_pending")
    if st.session_state.get("det_segment") not in choices:
        inside = detections["Model A"][flagged_any & detections["Model A"][truth_column]]
        st.session_state["det_segment"] = int(inside.index[0]) if len(inside) else (
            int(detections["Model A"][flagged_any].index[0]) if flagged_any.any() else 0)
    chosen = st.session_state["det_segment"]

    clicked = st.plotly_chart(
        timeline_figure(run, truth, detections, trace_sensor, truth_column, chosen, window),
        key="det_timeline", on_select="rerun", selection_mode="points",
        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
        width="stretch")
    # act on a click once: the chart keeps its selection after the rerun, and
    # an old click must not override a segment picked in the list below
    point = clicked_point(clicked)
    if point is not None and point != st.session_state.get("det_last_click"):
        st.session_state["det_last_click"] = point
        if int(point) in choices and int(point) != chosen:
            st.session_state["det_segment_pending"] = int(point)
            st.session_state.pop("det_sensor", None)
            st.rerun()

    # one segment -------------------------------------------------------------
    st.markdown("###### Why was this segment flagged?")

    def describe(i):
        a, b = detections["Model A"].loc[i], detections["Model B"].loc[i]
        who = [m for m, r in (("A", a), ("B", b)) if r["detected"]]
        where = "inside event" if a[truth_column] else "outside events"
        return (a["target_start_time"] + " - " + a["detection_time"] + "  ·  "
                + ("flagged by " + " and ".join(who) if who else "not flagged") + "  ·  " + where)

    only_flagged = st.toggle("List only flagged segments", value=True, key="det_only_flagged")
    options = [i for i in choices if flagged_any.loc[i]] if only_flagged and flagged_any.any() else choices
    if chosen not in options:
        options = sorted(set(options) | {chosen})
    chosen = st.selectbox("Segment", options, key="det_segment", format_func=describe)

    segment_rows = {m: detections[m].loc[chosen] for m in MODELS}
    segment = segment_rows["Model A"]
    ratio = pd.Series({s: max(r[s + "_score"] / r[s + "_threshold"] for r in segment_rows.values())
                       for s in SENSORS})
    default_sensor = picked_sensor if picked_sensor in SENSORS else ratio.idxmax()
    if st.session_state.get("det_sensor") not in SENSORS:
        st.session_state["det_sensor"] = default_sensor

    containing = truth_all[(truth_all["start_s"] <= segment["target_end_s"])
                           & (truth_all["end_s"] >= segment["target_end_s"])]
    if len(containing):
        names = "; ".join(short_id(e["event_id"]) + ": " + str(e["perturbation"])[:110]
                          + ("" if e["confirmed"] else " (not confirmed)")
                          for _, e in containing.iterrows())
        st.info("This segment ends inside an annotated event. " + names, icon=":material/warning:")
    else:
        st.caption("This segment ends outside every annotated event.")

    evidence, forecast = st.columns([2, 3], gap="medium")
    with evidence:
        st.plotly_chart(evidence_figure(segment_rows), width="stretch",
                        config={"displayModeBar": False})
        fired = {m: [s for s in SENSORS if r[s + "_flag"]] for m, r in segment_rows.items()}
        st.caption("Each bar is that sensor's mean absolute forecast error over the 30 s, "
                   "divided by its threshold. Over the dashed line means over the threshold. "
                   + " ".join(f"{m} flagged: {', '.join(v) if v else 'nothing'}." for m, v in fired.items()))
    with forecast:
        sensor = st.selectbox("Sensor", SENSORS, key="det_sensor",
                              format_func=lambda s: s + " - " + SENSOR_LABELS[s])
        st.plotly_chart(forecast_figure(run, segment, forecasts, chosen, sensor), width="stretch",
                        config={"displayModeBar": False})
        scores = {m: r[sensor + "_score"] for m, r in segment_rows.items()}
        limits = {m: r[sensor + "_threshold"] for m, r in segment_rows.items()}
        st.caption("The thin line is the 180 s the models saw; the shaded 30 s is what they "
                   "forecast. " + " ".join(
                       f"{m}: mean error {scores[m]:.4g} against threshold {limits[m]:.4g}"
                       + (" (over)." if scores[m] > limits[m] else ".") for m in MODELS))

    # events ------------------------------------------------------------------
    st.markdown("###### Which events did each model catch?")
    truth_events = truth.groupby("event_id", sort=False).agg(
        start=("start", "min"), end=("end", "max"), intervals=("start", "size"),
        confirmed=("confirmed", "first"), perturbation=("perturbation", "first")).reset_index()
    table = pd.DataFrame({
        "Event": truth_events["event_id"].map(short_id),
        "What happened": truth_events["perturbation"].fillna("").str.slice(0, 60),
        "Intervals": truth_events["intervals"],
        "From": truth_events["start"].map(lambda t: str(t).split()[-1]),
        "To": truth_events["end"].map(lambda t: str(t).split()[-1]),
    })

    def outcome(summary, event_id):
        if event_id not in summary.index:
            return "cannot be scored"
        row = summary.loc[event_id]
        if not row["caught"]:
            return f"missed (0 of {row['intervals']} scorable)" if row["intervals"] > 1 else "missed"
        text = f"{row['caught']} of {row['intervals']} scorable" if row["intervals"] > 1 else "caught"
        return text + f" · first {row['first_detection']} (+{int(row['delay_s'])} s)"

    for model in MODELS:
        summary = summaries[model].set_index("event_id")
        table[model[-1] + " · " + MODELS[model]] = truth_events["event_id"].map(lambda e: outcome(summary, e))
    st.dataframe(table, hide_index=True, width="stretch", height=min(420, 40 + 35 * len(table)))
    st.caption("A · LSTM and B · TCN: how many of the event's intervals the model flagged, its first "
               "flag and how long after the event's first interval began. An interval is scorable when "
               "at least one segment ends inside it; very short intervals and ones in the last seconds "
               "of the run are not. Segments end every 30 s, so the earliest possible flag comes up to "
               "30 s after an event begins.")

    # which sensors raise the alarms ----------------------------------------------
    st.markdown("###### Which sensors raise the alarms?")
    columns = st.columns(2, gap="medium")
    for col, model in zip(columns, MODELS):
        frame = detections[model]
        inside = frame[truth_column].to_numpy().astype(bool)
        counts = pd.DataFrame({
            "inside": [int((frame[s + "_flag"].to_numpy() & inside).sum()) for s in SENSORS],
            "outside": [int((frame[s + "_flag"].to_numpy() & ~inside).sum()) for s in SENSORS],
        }, index=SENSORS)
        counts = counts[(counts.sum(axis=1)) > 0].sort_values("inside", ascending=True)
        fig = go.Figure()
        if len(counts):
            fig.add_trace(go.Bar(y=list(counts.index), x=counts["inside"], orientation="h",
                                 name="inside an event", marker_color=COLOURS[model],
                                 hovertemplate="%{y}: %{x} segments inside events<extra></extra>"))
            fig.add_trace(go.Bar(y=list(counts.index), x=counts["outside"], orientation="h",
                                 name="outside, potential false alarm", marker_color=COLOURS[model],
                                 marker_pattern_shape="/", opacity=0.45,
                                 hovertemplate="%{y}: %{x} segments outside events<extra></extra>"))
        fig.update_layout(barmode="stack", height=90 + 26 * max(len(counts), 3), margin=dict(l=0, r=10, t=36, b=0),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          xaxis=dict(title="flagged segments", showgrid=True, gridcolor=EDGE, automargin=True),
                          yaxis=dict(automargin=True),
                          legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"))
        col.markdown("**" + model + " · " + MODELS[model] + "**")
        col.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("A segment can count for several sensors. Sensors that never went over their "
               "threshold are left out.")

    # forecast accuracy -------------------------------------------------------
    with st.expander("Forecast accuracy, thresholds and model settings for " + op):
        mae, limits = res["mae"], res["thresholds"]
        accuracy = pd.DataFrame({
            "Sensor": SENSORS,
            "MAE A · LSTM": mae.loc[list(SENSORS), "MAE Model A"].to_numpy(),
            "MAE B · TCN": mae.loc[list(SENSORS), "MAE Model B"].to_numpy(),
            "MAE persistence": mae.loc[list(SENSORS), "MAE Persistence"].to_numpy(),
            "Threshold A": limits.loc[list(SENSORS), "Model A"].to_numpy(),
            "Threshold B": limits.loc[list(SENSORS), "Model B"].to_numpy(),
        })
        st.dataframe(accuracy, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4g")
                                    for c in accuracy.columns if c != "Sensor"})
        n_normal = len(forecasts["normal_observed"])
        st.caption(f"Mean absolute error on the {n_normal} normal test windows, in each sensor's own "
                   "units (temperatures in °C). Persistence repeats the last reading and is a "
                   f"reference only. With {n_normal} normal test segments, the 99.9th percentile "
                   "is in practice the largest normal score.")
        settings = res["settings"]
        cols = st.columns(2)
        for col, (model, key) in zip(cols, (("Model A", "model_a"), ("Model B", "model_b"))):
            chosen_settings = settings[key]
            col.markdown(f"**{model} · {MODELS[model]}**")
            col.dataframe(pd.DataFrame({"Setting": [SETTING_NAMES.get(k, k) for k in chosen_settings],
                                        "Value": [str(v) for v in chosen_settings.values()]}),
                          hide_index=True, width="stretch")
            tuning = res["tuning"].get(model)
            if tuning is not None and len(tuning):
                score = "cv_score" if "cv_score" in tuning else tuning.columns[-1]
                col.caption(f"Chosen by purged 5-fold cross-validation on the training windows: "
                            f"score {tuning[score].min():.3f} (range {tuning[score].min():.3f}-"
                            f"{tuning[score].max():.3f} over {len(tuning)} settings; below 1 beats "
                            "repeating the last reading).")

    # every operating point -----------------------------------------------------
    with st.expander("All operating points at a glance"):
        overview = []
        for each in OPS:
            if not results_ready(each):
                overview.append({"Operating point": each})
                continue
            other = load_results(each)
            row_a = metric_row(other["metrics"], "Model A", "all annotated")
            row_b = metric_row(other["metrics"], "Model B", "all annotated")
            ev_a = event_summary(other["events"], "Model A", False)
            ev_b = event_summary(other["events"], "Model B", False)
            overview.append({
                "Operating point": each,
                "F1 A · LSTM": row_a["f1"], "F1 B · TCN": row_b["f1"],
                "F1 flag everything": flag_everything_f1(row_a),
                "Recall A": row_a["recall"], "Recall B": row_b["recall"],
                "False alarms A": int(row_a["fp"]), "False alarms B": int(row_b["fp"]),
                "Events caught A": f"{(ev_a['caught'] > 0).sum()} of {len(ev_a)}",
                "Events caught B": f"{(ev_b['caught'] > 0).sum()} of {len(ev_b)}",
                "Segments in events": f"{int(row_a['tp'] + row_a['fn'])} of "
                                      f"{int(row_a['tp'] + row_a['fp'] + row_a['fn'] + row_a['tn'])}",
            })
        st.dataframe(pd.DataFrame(overview), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                    for c in ("F1 A · LSTM", "F1 B · TCN", "F1 flag everything",
                                              "Recall A", "Recall B")})
        st.caption("All annotated events count. Where most of a run lies inside annotated events, "
                   "flagging everything already scores a high F1, so compare each model with that "
                   "column, not with 1.")
