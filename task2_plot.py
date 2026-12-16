# The detection timeline for one operating point (Task 2 milestone plot).
#
# Top: the 11 sensors of the anomalous run, with the annotated events shaded.
# Above each trace, a short bar marks every 30 s segment in which that
# sensor's score exceeded its threshold, one row per model.
# Bottom: the detection timeline from slide 2. One dot per flagged segment,
# placed at the segment's final reading. A filled dot falls inside an
# annotated event; a hollow dot falls outside one (a potential false alarm).
# Events of class "Anomaly" (not confirmed) are drawn paler than confirmed ones.

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from anomaly_annotations import SENSOR_LABELS
from palette import ANOMALY, SIGNAL
from task2_starter import SENSORS, load_recording

DAY = pd.Timestamp("2000-01-01")  # dummy date so plotly draws a time axis
MODEL_COLOURS = {"Model A": "#7b61c9", "Model B": "#1f9e89"}


def clock(times):
    return DAY + pd.to_timedelta(pd.Series(times, dtype="string").to_numpy())


def detection_timeline(op_folder, run_id, events, detections, title="", theme="plotly_white"):
    """detections: {"Model A": frame from make_detections + "truth" column, ...}"""
    frame = load_recording(f"{op_folder}/measurements/{run_id}.csv")
    x = clock(frame["Time"])

    n = len(SENSORS)
    fig = make_subplots(rows=n + 1, cols=1, shared_xaxes=True, vertical_spacing=0.006,
                        row_heights=[1.0] * n + [2.4])

    shapes = []
    for row, sensor in enumerate(SENSORS, start=1):
        fig.add_trace(go.Scattergl(x=x, y=frame[sensor], mode="lines", line=dict(color=SIGNAL, width=1),
                                   name=sensor, showlegend=False,
                                   hovertemplate=f"{sensor}: %{{y:.3f}}<br>%{{x|%H:%M:%S}}<extra>{SENSOR_LABELS[sensor]}</extra>"),
                      row=row, col=1)
        fig.update_yaxes(title_text=sensor, title_standoff=4, title_font=dict(size=11), tickfont=dict(size=9),
                         nticks=3, row=row, col=1)
        # headroom above the trace for the flag bars
        low, high = frame[sensor].min(), frame[sensor].max()
        pad = (high - low) or 1.0
        fig.update_yaxes(range=[low - 0.08 * pad, high + 0.55 * pad], row=row, col=1)

        axis = "y" if row == 1 else f"y{row}"
        for band, (model, flags) in enumerate(detections.items()):
            hits = flags[flags[f"{sensor}_flag"]]
            for x0, x1 in zip(clock(hits["target_start_time"]), clock(hits["detection_time"])):
                shapes.append(dict(type="rect", xref="x", yref=f"{axis} domain", x0=x0, x1=x1,
                                   y0=0.86 - 0.14 * band, y1=0.98 - 0.14 * band,
                                   fillcolor=MODEL_COLOURS[model], line_width=0, layer="above"))

    # annotated events, shaded across every panel (unconfirmed ones paler)
    for _, event in events.iterrows():
        for row in range(1, n + 2):
            axis = "y" if row == 1 else f"y{row}"
            shapes.append(dict(type="rect", xref="x", yref=f"{axis} domain", y0=0, y1=1,
                               x0=DAY + event["start"], x1=DAY + event["end"],
                               fillcolor=ANOMALY, opacity=0.16 if event["confirmed"] else 0.07,
                               line_width=0, layer="below"))
    # adding shapes one at a time gets very slow when there are thousands of them
    fig.update_layout(shapes=shapes)

    # bottom panel: expert annotation and both models on one axis
    last = n + 1
    lanes = ["Expert annotation", *detections.keys()]
    lane_y = {lane: len(lanes) - i for i, lane in enumerate(lanes)}
    # unconfirmed first, so confirmed events are drawn on top where they overlap
    for _, event in events.sort_values("confirmed").iterrows():
        fig.add_trace(go.Scatter(x=[DAY + event["start"], DAY + event["end"]],
                                 y=[lane_y["Expert annotation"]] * 2, mode="lines",
                                 line=dict(color=ANOMALY, width=14), opacity=1.0 if event["confirmed"] else 0.4,
                                 showlegend=False,
                                 hovertemplate=f"{event['event_id']} ({event['status']})<br>"
                                               f"{event['perturbation'][:120]}<extra></extra>"),
                      row=last, col=1)

    for model, flags in detections.items():
        hits = flags[flags["detected"]]
        sensors = hits[[f"{s}_flag" for s in SENSORS]].apply(
            lambda r: ", ".join(s for s in SENSORS if r[f"{s}_flag"]), axis=1)
        for inside, label in ((True, "inside an annotated event"), (False, "outside, potential false alarm")):
            pick = hits["truth"].to_numpy() == inside
            fig.add_trace(go.Scatter(
                x=clock(hits.loc[pick, "detection_time"]), y=[lane_y[model]] * int(pick.sum()),
                mode="markers", name=f"{model}: {label}",
                marker=dict(size=9, color=MODEL_COLOURS[model] if inside else "white",
                            line=dict(color=MODEL_COLOURS[model], width=1.6)),
                customdata=sensors[pick],
                hovertemplate=f"{model}<br>flagged at %{{x|%H:%M:%S}}<br>sensors: %{{customdata}}<extra></extra>"),
                row=last, col=1)

    fig.update_yaxes(tickvals=list(lane_y.values()), ticktext=list(lane_y.keys()), range=[0.4, len(lanes) + 0.6],
                     showgrid=False, tickfont=dict(size=12), row=last, col=1)
    fig.update_xaxes(tickformat="%H:%M", row=last, col=1, title_text="Time within the run (clock time)")

    for model, colour in MODEL_COLOURS.items():
        if model in detections:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{model}: sensor over its threshold (bar)",
                                     marker=dict(symbol="square", size=10, color=colour)), row=1, col=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Annotated event",
                             marker=dict(symbol="square", size=12, color=ANOMALY, opacity=0.4)), row=1, col=1)
    if not events["confirmed"].all():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Annotated, not confirmed",
                                 marker=dict(symbol="square", size=12, color=ANOMALY, opacity=0.15)), row=1, col=1)

    fig.update_layout(template=theme, height=1150, width=1500, title=dict(text=title, x=0.01, font=dict(size=18)),
                      margin=dict(l=130, r=20, t=110, b=60),
                      legend=dict(orientation="h", yanchor="bottom", y=1.012, x=0, font=dict(size=11)),
                      hovermode="closest")
    return fig
