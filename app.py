# Catching anomalies in a distillation column, on one screen.
#
# Top: the controls and the headline numbers. Middle: the detection timeline
# (Task 2), the chart the page is built around, and why the selected segment
# was flagged. Bottom: four smaller charts, two for Task 2 and two for Task 1.
# The button in each card's corner opens that chart larger, with its
# explanation; the plant drawing and the tables sit under "More".
# The Task 2 pieces live in detection.py.
# Run with: streamlit run app.py

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import detection as det
import plant
from anomaly_annotations import OPS, SENSOR_LABELS, SENSORS
from data import ANOMALOUS_RUN, DAY, NORMAL_RUN, data_missing, load_events, load_run, run_path
from impact import headline, impact_matrix
from palette import ANOMALY, EDGE, MODEL_A, MODEL_B, NORMAL, SIGNAL

st.set_page_config(page_title="Catching Anomalies in a Distillation Column",
                   page_icon=":material/science:", layout="wide")

# chart heights on the page, chosen so that everything fits a laptop screen
# (about 1440 x 820 px of browser window) without scrolling. "Chart size"
# under More scales them for a smaller or a larger screen.
SIZES = {"Small screen": 0.72, "Laptop": 1.0, "Large screen": 1.3}
scale = SIZES.get(st.session_state.get("chart_size") or "Laptop", 1.0)
HERO_H = int(288 * scale)
WHY_H = HERO_H - 62     # the segment list and its status line take the rest
CARD_H = int(222 * scale)
BIG_H = 520

st.html("""
<style>
[data-testid="stMainBlockContainer"] { padding: 2.7rem 1.1rem 0.3rem 1.1rem !important;
                                       max-width: 100% !important; }
[data-testid="stHeader"] { height: 2.5rem !important; min-height: 2.5rem !important; }
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap: 0.4rem; }
[data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] { gap: 0.55rem; }
[class*="st-key-card_"] { padding: 0.45rem 0.6rem 0.35rem 0.6rem !important; gap: 0.2rem !important; }
.st-key-card_hero { border: 1.5px solid rgba(240, 128, 48, 0.6) !important;
                    box-shadow: 0 0 14px rgba(240, 128, 48, 0.12); }
.app-title { font-weight: 700; font-size: 1.08rem; line-height: 1.2; }
.app-sub { font-size: 0.74rem; opacity: 0.62; line-height: 1.25; }
.card-title { font-weight: 650; font-size: 0.86rem; margin-right: 0.45rem; }
.st-key-card_hero .card-title { font-size: 0.98rem; }
.card-note { font-size: 0.72rem; opacity: 0.62; }
.card-head { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; line-height: 1.9; min-width: 0; }
[class*="st-key-card_"] [data-testid="stElementContainer"]:has(.card-head) { min-width: 0; flex: 1 1 0; }
.st-key-fc_sensor [data-baseweb="select"] > div { min-height: 1.85rem; height: 1.85rem; font-size: 0.8rem; }
.status { font-size: 0.74rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
          opacity: 0.85; line-height: 1.3; }
.kpis { display: flex; gap: 0.5rem; }
.kpi { flex: 1 1 0; min-width: 0; border: 1px solid rgba(128, 128, 128, 0.28);
       border-radius: 0.5rem; padding: 0.28rem 0.6rem 0.3rem 0.6rem; }
.kpi .l { font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.62;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi .v { font-size: 1.15rem; font-weight: 650; line-height: 1.3; white-space: nowrap; overflow: hidden;
          text-overflow: ellipsis; }
.kpi .s { font-size: 0.68rem; opacity: 0.62; white-space: nowrap; overflow: hidden;
          text-overflow: ellipsis; }
.chip-a { color: #9b87f5; } .chip-b { color: #26b5a0; } .chip-c { color: #e86aa6; }
.chip-o { color: #f08030; }
</style>
""")

if data_missing():
    st.error("Could not find the folder batch_distillation_dataset next to app.py.")
    st.stop()

# values chosen in a dialog or by a click are applied here, before the
# widgets they belong to are built: streamlit only lets a widget's value be
# set at that moment
for name in ("sensor", "det_segment", "event_focus"):
    if name + "_pending" in st.session_state:
        st.session_state[name] = st.session_state.pop(name + "_pending")


def plotly_click(state):
    """customdata of the last clicked point (bare or in a one-element list)."""
    value = det.clicked_point(state)
    return "" if value is None else str(value)


# ------------------------------------------------------------------ Task 1 charts

def heatmap_figure(matrix, highlight, height, compact):
    """How far each sensor moved during each confirmed anomaly, in sd."""
    limit = float(np.nanpercentile(matrix.abs().to_numpy(), 95)) or 1.0
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(), x=list(matrix.columns), y=[det.short_id(i) for i in matrix.index],
        zmid=0, zmin=-limit, zmax=limit,
        colorscale=[[0, "#4a6fa5"], [0.5, "rgba(140, 140, 140, 0.12)"], [1, ANOMALY]],
        text=matrix.round(1).to_numpy(), texttemplate=None if compact else "%{text}",
        textfont=dict(size=10), showscale=not compact,
        hovertemplate="%{x} during %{y}<br>%{z:.1f} sd<extra></extra>",
        colorbar=dict(title="sd", thickness=10, len=0.8)))
    shapes = [dict(type="rect", xref="x", yref="paper", x0=list(matrix.columns).index(highlight) - 0.5,
                   x1=list(matrix.columns).index(highlight) + 0.5, y0=0, y1=1,
                   line=dict(color=ANOMALY, width=2), fillcolor="rgba(0,0,0,0)")] \
        if highlight in list(matrix.columns) else []
    fig.update_layout(shapes=shapes, height=height, margin=dict(l=0, r=0, t=4, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=10 if compact else 12),
                      xaxis=dict(side="top", tickangle=-45 if compact else 0, automargin=True),
                      yaxis=dict(autorange="reversed", automargin=True))
    return fig


def ranking_figure(matrix, height):
    order = matrix.abs().max(axis=1).sort_values(ascending=False)
    fig = go.Figure(go.Bar(
        x=order.to_numpy(), y=[det.short_id(i) for i in order.index], orientation="h",
        marker_color=ANOMALY, text=[f"{v:.0f}" for v in order], textposition="outside",
        hovertemplate="%{y}: %{x:.1f} sd<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=4, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="strongest response (sd)", showgrid=True, gridcolor=EDGE,
                                 automargin=True),
                      yaxis=dict(autorange="reversed", automargin=True))
    return fig


def comparison_figure(run, normal, truth, sensor, window, height, compact):
    """The anomalous run and the normal run, both starting at the same time,
    with the annotated events shaded."""
    start = run["clock"].iloc[0]
    normal_clock = start + (normal["offset"] - normal["offset"].iloc[0])
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=run["clock"], y=run[sensor], mode="lines", name="anomalous run",
                               line=dict(color=SIGNAL, width=1.2)))
    fig.add_trace(go.Scattergl(x=normal_clock, y=normal[sensor], mode="lines", name="normal run",
                               line=dict(color=NORMAL, width=1)))
    shapes = [dict(type="rect", xref="x", yref="paper", x0=DAY + e["start"], x1=DAY + e["end"], y0=0, y1=1,
                   fillcolor=ANOMALY, opacity=0.2 if e["confirmed"] else 0.08, line_width=0, layer="below")
              for _, e in truth.iterrows()]
    fig.update_layout(shapes=shapes, height=height, margin=dict(l=0, r=0, t=4, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=10 if compact else 12), hovermode="x unified",
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
                      yaxis_title=None if compact else sensor)
    fig.update_xaxes(tickformat="%H:%M", showgrid=False, automargin=True, nticks=5 if compact else None)
    fig.update_yaxes(showgrid=True, gridcolor=EDGE, automargin=True, nticks=5 if compact else None)
    if window is not None:
        fig.update_xaxes(range=list(window))
        inside = pd.concat([run.loc[run["clock"].between(*window), sensor],
                            normal.loc[normal_clock.between(*window), sensor]])
        if len(inside):
            pad = float(inside.max() - inside.min()) * 0.08 or 1.0
            fig.update_yaxes(range=[float(inside.min()) - pad, float(inside.max()) + pad])
    return fig


# ------------------------------------------------------------------ page pieces

def card_head(title, note, key, extra=None):
    """A card's title line with its enlarge button. Returns True on a click."""
    with st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=False):
        st.html(f'<div class="card-head"><span class="card-title">{title}</span>'
                f'<span class="card-note">{note}</span></div>', width="stretch")
        if extra:
            extra()
        return st.button(":material/open_in_full:", key="open_" + key, type="tertiary",
                         help="Open larger, with the explanation")


def tile(label, value, sub, tip):
    return (f'<div class="kpi" title="{html.escape(tip)}"><div class="l">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


def seconds(value):
    return "-" if pd.isna(value) else f"+{int(value)} s"


# ------------------------------------------------------------------ the controls

bar = st.columns([2.45, 0.75, 1.85, 1.75, 1.75, 0.8], gap="small", vertical_alignment="center")
bar[0].html('<div class="app-title">Catching anomalies in a distillation column</div>'
            '<div class="app-sub">Task 1: how the sensors react · Task 2: three forecasters detect</div>')
op = bar[1].selectbox("Operating point", OPS, key="op", label_visibility="collapsed")

# a new operating point starts from a clean selection
if st.session_state.get("shown_op") != op:
    st.session_state["shown_op"] = op
    for key in ("sensor", "det_segment", "event_focus", "fc_sensor", "fc_for", "det_last_click",
                "det_timeline", "det_truth"):
        st.session_state.pop(key, None)

if not det.results_ready(op):
    st.warning(f"No Task 2 results for {op} yet. Run `python task2_run.py {op}` first.")
    st.stop()

res = det.load_results(op)
detections = res["detections"]
truth_all = det.load_truth(op)
run = load_run(run_path(op, ANOMALOUS_RUN))
normal = load_run(run_path(op, NORMAL_RUN))
forecasts = det.load_forecasts(op)
matrix = impact_matrix(op)
task1 = headline(op)

# which events count as anomalous
truth_label, truth_column, truth = "all annotated", "truth", truth_all
with bar[4]:
    if not truth_all["confirmed"].all():
        choice = st.segmented_control(
            "Count as anomalous", ["All events", "Confirmed only"], default="All events",
            key="det_truth", label_visibility="collapsed",
            help="Some events here have class Anomaly rather than ConfirmedAnomaly. This choice "
                 "changes the scores and which dots count as inside an event.")
        if choice == "Confirmed only":
            truth_label, truth_column = "confirmed only", "truth_confirmed"
            truth = truth_all[truth_all["confirmed"]]
    else:
        st.html('<div class="card-note">All annotated events here are confirmed.</div>')

models = res["models"]
flagged_any = pd.Series(np.logical_or.reduce([detections[m]["detected"].to_numpy() for m in models]),
                        index=detections["Model A"].index)
flag_counts = pd.Series({s: int(np.logical_or.reduce([detections[m][s + "_flag"] for m in models]).sum())
                         for s in SENSORS})
if st.session_state.get("sensor") not in SENSORS:
    st.session_state["sensor"] = flag_counts.idxmax()
sensor = bar[2].selectbox("Sensor", SENSORS, key="sensor", label_visibility="collapsed",
                          format_func=lambda s: s + " · " + SENSOR_LABELS[s])

spans = det.event_spans(truth)
focus_options = ["Whole run"] + list(spans.index)
if st.session_state.get("event_focus") not in focus_options:
    st.session_state["event_focus"] = "Whole run"
focus = bar[3].selectbox(
    "Zoom to", focus_options, key="event_focus", label_visibility="collapsed",
    format_func=lambda e: "Whole run" if e == "Whole run" else "Zoom to " + det.short_id(e) + " · "
    + str(spans.loc[e, "start"]).split()[-1][:5] + "-" + str(spans.loc[e, "end"]).split()[-1][:5])



def ask_for(name):
    """A button under More was pressed: open its dialog, and build the menu
    under a new key so it comes back closed (callbacks run before the page)."""
    st.session_state["dialog_request"] = name
    st.session_state["more_round"] = st.session_state.get("more_round", 0) + 1


with bar[5].popover("More", icon=":material/menu:", width="stretch",
                    key="more_" + str(st.session_state.get("more_round", 0))):
    for label, icon, name in (("How to read this page", ":material/help:", "help"),
                              ("Plant diagram", ":material/account_tree:", "plant"),
                              ("Events caught, per event", ":material/table_rows:", "events"),
                              ("Forecast accuracy (MAE, RMSE)", ":material/tune:", "accuracy"),
                              ("All operating points", ":material/table_chart:", "overview")):
        st.button(label, icon=icon, key="more_" + name, width="stretch", type="tertiary",
                  on_click=ask_for, args=(name,))
    st.segmented_control("Chart size", list(SIZES), default="Laptop", key="chart_size",
                         help="Laptop fits a window of about 1440 x 820 px without scrolling. "
                              "Pick Large screen for a bigger monitor or projector at full screen.")


open_dialog = st.session_state.pop("dialog_request", None)


# ------------------------------------------------------------------ the headline numbers

rows, summaries = det.numbers(res, truth_label)
caught = {m: int((summaries[m]["caught"] > 0).sum()) for m in models}
delay = {m: summaries[m].loc[summaries[m]["caught"] > 0, "delay_s"].median() for m in models}
scorable = len(summaries["Model A"])
normal_segments = int(rows["Model A"]["fp"] + rows["Model A"]["tn"])
spans_all = det.event_spans(truth_all)
unconfirmed = int((~spans_all["confirmed"]).sum())
CHIP = {"Model A": "chip-a", "Model B": "chip-b", "Model C": "chip-c"}
letters = " · ".join(m[-1] for m in models)


def per_model(values, unit=""):
    """One number per model, each in its model's colour."""
    return " · ".join(f'<span class="{CHIP[m]}">{values[m]}</span>' for m in models) + unit


SEGMENT_TIP = ("Segment scores: a 30 s segment counts as anomalous when its last reading falls inside an "
               "annotated event. P is precision, R recall.")
st.html('<div class="kpis">' + "".join([
    tile("Annotated events", str(len(spans)),
         f"{len(truth)} intervals · " + (f"{unconfirmed} unconfirmed" if unconfirmed else "all confirmed"),
         "Events in the expert annotation of the anomalous run. One event can have several time intervals."),
    tile("Sensors reacting", f"{task1['reacting']} of 11",
         f"strongest {task1['worst_sensor']} · {task1['worst_value']:.0f} sd",
         "Task 1: sensors that moved more than 2 standard deviations (of the normal run) during "
         "at least one confirmed anomaly."),
    *[tile(f"F1 · {m[-1]} · {det.MODELS[m]}", f'<span class="{CHIP[m]}">{rows[m]["f1"]:.2f}</span>',
           f"P {rows[m]['precision']:.2f} · R {rows[m]['recall']:.2f}", SEGMENT_TIP
           + (" Model C, a Transformer, is an extra comparison next to the two required models."
              if m == "Model C" else ""))
      for m in models],
    tile("F1 baselines", f"{det.flag_everything_f1(rows['Model A']):.2f}",
         f"flag all · persistence {rows['Persistence']['f1']:.2f}",
         "Flagging every segment scores this F1 without any model; compare the models with it, "
         "not with 1. Persistence is the same pipeline with a forecast that repeats the last reading."),
    tile("Events caught · " + letters, per_model(caught),
         f"of {scorable} scorable events",
         "An event counts as caught when a flagged segment ends inside any of its intervals."),
    tile("First flag · " + letters,
         per_model({m: "-" if pd.isna(delay[m]) else f"{delay[m]:.0f}" for m in models}, " s"),
         "median delay after event start",
         "For each caught event, the time from the start of the annotated interval to the model's first "
         "flag inside it; median over the caught events. Segments end every 30 s."),
    tile("False alarms · " + letters, per_model({m: int(rows[m]["fp"]) for m in models}),
         f"of {normal_segments} normal segments",
         "Flagged segments that end outside every annotated event. Some sit just after an event, "
         "while the process is still settling."),
]) + "</div>")


# ------------------------------------------------------------------ the selected segment

choices = list(detections["Model A"].index)
if st.session_state.get("det_segment") not in choices:
    inside = detections["Model A"][flagged_any & detections["Model A"][truth_column]]
    st.session_state["det_segment"] = int(inside.index[0]) if len(inside) else (
        int(detections["Model A"][flagged_any].index[0]) if flagged_any.any() else 0)
chosen = st.session_state["det_segment"]

window = None
if focus != "Whole run":
    margin = pd.Timedelta("10min")
    window = (DAY + spans.loc[focus, "start"] - margin, DAY + spans.loc[focus, "end"] + margin)


# ------------------------------------------------------------------ middle row

hero, why = st.columns([2.25, 1], gap="small")

with hero:
    with st.container(border=True, key="card_hero"):
        if card_head("Detection timeline",
                     f'<span class="chip-o">▬</span> annotated event &nbsp;● flag inside &nbsp;○ flag outside'
                     f' &nbsp;· click a dot to explain it · trace: {sensor}', "hero"):
            open_dialog = "timeline"
        clicked = st.plotly_chart(
            det.timeline_figure(run, truth, detections, sensor, truth_column, chosen, window,
                                height=HERO_H, compact=True),
            key="det_timeline", on_select="rerun", selection_mode="points",
            config={"displayModeBar": False}, width="stretch")
        # act on a click once: the chart keeps its selection after the rerun,
        # and an old click must not override a segment picked in the list
        point = det.clicked_point(clicked)
        if point is not None and point != st.session_state.get("det_last_click"):
            st.session_state["det_last_click"] = point
            if int(point) in choices and int(point) != chosen:
                st.session_state["det_segment_pending"] = int(point)
                st.rerun()

with why:
    with st.container(border=True, key="card_why"):
        if card_head("Why was this segment flagged?", "", "why"):
            open_dialog = "why"
        options = [i for i in choices if flagged_any.loc[i]] or choices
        if chosen not in options:
            options = sorted(set(options) | {chosen})
        chosen = st.selectbox("Segment", options, key="det_segment", label_visibility="collapsed",
                              format_func=lambda i: det.describe_segment(detections, i, truth))
        segment_rows = {m: detections[m].loc[chosen] for m in models}
        segment = segment_rows["Model A"]
        containing = det.containing_events(truth_all, segment)
        if len(containing):
            names = "; ".join(det.short_id(e["event_id"]) + ": " + str(e["perturbation"])
                              + ("" if e["confirmed"] else " (not confirmed)")
                              for _, e in containing.iterrows())
            st.html(f'<div class="status" title="{html.escape(names)}"><span class="chip-o">●</span> '
                    f'Inside {html.escape(names)}</div>')
        else:
            st.html('<div class="status">○ Ends outside every annotated event: a potential false alarm.</div>')
        st.plotly_chart(det.evidence_figure(segment_rows, height=WHY_H, compact=True, top=5),
                        width="stretch", config={"displayModeBar": False})

ratios = det.score_ratios(segment_rows)
if st.session_state.get("fc_for") != chosen or st.session_state.get("fc_sensor") not in SENSORS:
    st.session_state["fc_for"] = chosen
    st.session_state["fc_sensor"] = ratios.max(axis=1).idxmax()


# ------------------------------------------------------------------ bottom row

cards = st.columns(4, gap="small")

with cards[0]:
    with st.container(border=True, key="card_forecast"):
        def pick_forecast_sensor():
            st.selectbox("Forecast sensor", SENSORS, key="fc_sensor", label_visibility="collapsed",
                         width=105)
        if card_head("Forecast vs measured", "", "forecast", extra=pick_forecast_sensor):
            open_dialog = "forecast"
        fc_sensor = st.session_state["fc_sensor"]
        st.plotly_chart(det.forecast_figure(run, segment, forecasts, chosen, fc_sensor,
                                            height=CARD_H, compact=True),
                        width="stretch", config={"displayModeBar": False})

with cards[1]:
    with st.container(border=True, key="card_alarms"):
        if card_head("Sensors raising alarms",
                     '<span class="chip-a">■ A</span> <span class="chip-b">■ B</span> <span class="chip-c">■ C</span> · '
                     'hatched = outside', "alarms"):
            open_dialog = "alarms"
        st.plotly_chart(det.alarms_figure(detections, truth_column, height=CARD_H, compact=True),
                        width="stretch", config={"displayModeBar": False})

with cards[2]:
    with st.container(border=True, key="card_heatmap"):
        if card_head("Sensor response per event", "Task 1 · in sd", "heatmap"):
            open_dialog = "heatmap"
        if matrix.empty:
            st.caption("No confirmed anomalies at this operating point.")
        else:
            st.plotly_chart(heatmap_figure(matrix, sensor, height=CARD_H, compact=True),
                            width="stretch", config={"displayModeBar": False})

with cards[3]:
    with st.container(border=True, key="card_compare"):
        if card_head("Anomalous vs normal run", f"Task 1 · {sensor}", "compare"):
            open_dialog = "compare"
        close = None
        if focus != "Whole run":
            pad = pd.Timedelta("5min")
            close = (DAY + spans.loc[focus, "start"] - pad, DAY + spans.loc[focus, "end"] + pad)
        st.plotly_chart(comparison_figure(run, normal, truth, sensor, close, height=CARD_H, compact=True),
                        width="stretch", config={"displayModeBar": False})


# ------------------------------------------------------------------ the dialogs

@st.dialog("Detection timeline", width="large")
def timeline_dialog():
    st.caption("Model A (an LSTM), Model B (a TCN) and Model C (a Transformer, an extra comparison) forecast "
               "the next 30 s of all 11 sensors from the previous 180 s; each was trained on the normal run of "
               "this operating point only, with the same inputs and tuning. A 30 s "
               "segment is flagged when any sensor's mean absolute forecast error is above that "
               "sensor's threshold, the 99.9th percentile of the errors on the normal test windows. "
               "Each dot is a flagged segment at its last reading: filled inside an annotated event, "
               "hollow outside it. Orange bands are the events (paler: not confirmed). Drag to zoom, "
               "double-click to reset, click a dot to explain it on the page.")
    state = st.plotly_chart(
        det.timeline_figure(run, truth, detections, sensor, truth_column, chosen, window,
                            height=BIG_H, compact=False),
        key="dlg_timeline", on_select="rerun", selection_mode="points",
        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}, width="stretch")
    point = det.clicked_point(state)
    if point is not None and int(point) in choices:
        st.session_state["det_segment_pending"] = int(point)
        st.rerun()
    st.markdown("**Which events did each model catch?**")
    st.dataframe(det.events_table(res, truth, truth_label), hide_index=True, width="stretch")
    st.caption(det.EVENTS_NOTE)


@st.dialog("Why was this segment flagged?", width="large", on_dismiss="rerun")
def why_dialog():
    flagged = [i for i in choices if flagged_any.loc[i]]
    only = st.toggle("List only flagged segments", value=bool(flagged), key="dlg_only_flagged")
    options = flagged if only and flagged else choices
    if chosen not in options:
        options = sorted(set(options) | {chosen})
    picked = st.selectbox("Segment", options, index=options.index(chosen), key="dlg_segment",
                          format_func=lambda i: det.describe_segment(detections, i, truth))
    if picked != chosen:
        st.session_state["det_segment_pending"] = picked
    rows_here = {m: detections[m].loc[picked] for m in models}
    here = rows_here["Model A"]
    inside = det.containing_events(truth_all, here)
    if len(inside):
        st.info("This segment ends inside an annotated event. " + "; ".join(
            det.short_id(e["event_id"]) + ": " + str(e["perturbation"])
            + ("" if e["confirmed"] else " (not confirmed)") for _, e in inside.iterrows()),
            icon=":material/warning:")
    else:
        st.caption("This segment ends outside every annotated event.")
    left, right = st.columns([2, 3], gap="medium")
    with left:
        st.plotly_chart(det.evidence_figure(rows_here, height=420), width="stretch",
                        config={"displayModeBar": False})
        fired = {m: [s for s in SENSORS if r[s + "_flag"]] for m, r in rows_here.items()}
        st.caption("Each bar is that sensor's mean absolute forecast error over the 30 s, divided by its "
                   "threshold. Over the dashed line means over the threshold. " + " ".join(
                       f"{m} flagged: {', '.join(v) if v else 'nothing'}." for m, v in fired.items()))
    with right:
        best = det.score_ratios(rows_here).max(axis=1).idxmax()
        which = st.selectbox("Sensor", SENSORS, index=SENSORS.index(best), key="dlg_why_sensor",
                             format_func=lambda s: s + " · " + SENSOR_LABELS[s])
        st.plotly_chart(det.forecast_figure(run, here, forecasts, picked, which, height=380),
                        width="stretch", config={"displayModeBar": False})
        st.caption("The thin line is the 180 s the models saw; the shaded 30 s is what they forecast. "
                   + " ".join(f"{m}: mean error {r[which + '_score']:.4g} against threshold "
                              f"{r[which + '_threshold']:.4g}"
                              + (" (over)." if r[which + "_score"] > r[which + "_threshold"] else ".")
                              for m, r in rows_here.items()))


@st.dialog("Forecast vs measured", width="large")
def forecast_dialog():
    which = st.selectbox("Sensor", SENSORS, index=SENSORS.index(st.session_state["fc_sensor"]),
                         key="dlg_fc_sensor", format_func=lambda s: s + " · " + SENSOR_LABELS[s])
    st.caption("Segment " + det.describe_segment(detections, chosen, truth) + ".")
    st.plotly_chart(det.forecast_figure(run, segment, forecasts, chosen, which, height=BIG_H - 80),
                    width="stretch", config={"displaylogo": False})
    st.caption("The thin line is the 180 s the models saw; the thick line in the shaded 30 s is what "
               "was measured, the dashed lines what each model forecast. The segment score is the mean "
               "absolute gap over those 30 s. "
               + " ".join(f"{m}: mean error {r[which + '_score']:.4g} against threshold "
                          f"{r[which + '_threshold']:.4g}"
                          + (" (over)." if r[which + "_score"] > r[which + "_threshold"] else ".")
                          for m, r in segment_rows.items()))


@st.dialog("Which sensors raise the alarms?", width="large")
def alarms_dialog():
    st.plotly_chart(det.alarms_figure(detections, truth_column, height=BIG_H), width="stretch",
                    config={"displayModeBar": False})
    st.caption("For each sensor, how many 30 s segments it pushed over its threshold. Solid: the segment "
               "ends inside an annotated event. Hatched: outside, a potential false alarm. A segment can "
               "count for several sensors. Sensors that never went over their threshold are left out.")


@st.dialog("How did each sensor respond to each anomaly?", width="large")
def heatmap_dialog():
    if matrix.empty:
        st.write("No confirmed anomalies at this operating point.")
        return
    st.plotly_chart(heatmap_figure(matrix, sensor, height=90 + 38 * len(matrix), compact=False),
                    width="stretch", config={"displayModeBar": False})
    st.caption("The furthest each sensor moved during the confirmed anomaly, against the five minutes "
               "before it, in standard deviations of that sensor in the normal run. Orange is up, blue "
               "is down. The outlined column is the sensor chosen at the top of the page.")
    left, right = st.columns([3, 2], gap="medium")
    with left:
        st.markdown("**Strongest response per anomaly**")
        st.plotly_chart(ranking_figure(matrix, 80 + 32 * len(matrix)), width="stretch",
                        config={"displayModeBar": False})
    with right:
        events = load_events(op)
        confirmed = events[events["confirmed"]]
        table = confirmed.groupby("event_id").agg(type=("category", "first"), intervals=("interval", "size"),
                                                  start=("start", "min"), end=("end", "max"))
        table["minutes"] = ((table["end"] - table["start"]).dt.total_seconds() / 60).round(1)
        st.markdown("**The confirmed anomalies**")
        st.dataframe(table.reset_index()[["event_id", "type", "intervals", "minutes"]].rename(
            columns={"event_id": "Anomaly", "type": "Type", "intervals": "Intervals", "minutes": "Minutes"}),
            hide_index=True, width="stretch")


@st.dialog("What happened during one anomaly?", width="large")
def compare_dialog():
    every = det.event_spans(truth_all)
    left, right = st.columns(2)
    event = left.selectbox("Anomaly", list(every.index),
                           index=list(every.index).index(focus) if focus in every.index else 0,
                           key="dlg_event", format_func=lambda e: det.short_id(e) + " · "
                           + str(every.loc[e, "perturbation"])[:70])
    which = right.selectbox("Sensor", SENSORS, index=SENSORS.index(sensor), key="dlg_compare_sensor",
                            format_func=lambda s: s + " · " + SENSOR_LABELS[s])
    pad = pd.Timedelta("5min")
    close = (DAY + every.loc[event, "start"] - pad, DAY + every.loc[event, "end"] + pad)
    near, whole = st.columns([3, 2], gap="medium")
    with near:
        st.markdown("**During the anomaly, five minutes either side**")
        st.plotly_chart(comparison_figure(run, normal, truth_all, which, close, height=380, compact=False),
                        width="stretch", config={"displayModeBar": False})
    with whole:
        st.markdown("**The whole runs**")
        st.plotly_chart(comparison_figure(run, normal, truth_all, which, None, height=380, compact=False),
                        width="stretch", config={"displayModeBar": False})
    st.caption(str(every.loc[event, "perturbation"]) + " · The normal run is drawn from the same start "
               "time. Lines apart the whole way differ at run level, not only during the anomaly.")


@st.dialog("Plant diagram", width="large")
def plant_dialog():
    sources = []
    for value in load_events(op).query("confirmed")["source_ids"]:
        sources += [s.strip() for s in value.split(",") if s.strip()]
    state = st.plotly_chart(plant.figure(None, sensor, plant.disturbance_units(sources)),
                            key="dlg_plant", on_select="rerun", selection_mode="points",
                            config={"displayModeBar": False}, width="stretch")
    st.caption("Red dots are where a disturbance was applied. Click a sensor (or a unit, for its first "
               "sensor) to show it on the page.")
    clicked = plotly_click(state)
    if clicked.startswith("sensor:") or clicked.startswith("unit:"):
        name = clicked[7:] if clicked.startswith("sensor:") else (
            (plant.UNITS.get(clicked[5:], {}).get("sensors") or [None])[0])
        if name in SENSORS:
            st.session_state["sensor_pending"] = name
            st.rerun()


@st.dialog("Events caught, per event", width="large")
def events_dialog():
    st.dataframe(det.events_table(res, truth, truth_label), hide_index=True, width="stretch")
    st.caption(det.EVENTS_NOTE)


@st.dialog("Forecast accuracy (MAE, RMSE) and settings", width="large")
def accuracy_dialog():
    det.show_accuracy(res, op, forecasts)


@st.dialog("All operating points", width="large")
def overview_dialog():
    st.dataframe(det.overview_table(), hide_index=True, width="stretch", column_config=det.OVERVIEW_FORMAT)
    st.caption("All annotated events count. Where most of a run lies inside annotated events, flagging "
               "everything already scores a high F1, so compare each model with that column, not with 1.")


@st.dialog("How to read this page", width="large")
def help_dialog():
    st.markdown("""
**Task 2, top and middle.** Model A (an LSTM) and Model B (a TCN), the two required models, and
Model C (a Transformer, added as an extra comparison) look at the last 180 s of all
11 sensors and forecast the next 30 s. When any sensor's forecast error is larger than anything
seen on normal data (its 99.9th percentile), that 30 s segment is flagged.

- **Numbers strip:** F1, precision and recall per model on 30 s segments; compare F1 with the
  *flag everything* baseline, not with 1. Events caught, the median delay to the first flag, and
  false alarms (flags outside every event).
- **Detection timeline:** the chosen sensor on top; below it the expert annotation and one row
  per model. Filled dots are flags inside an event, hollow dots flags outside. Click a dot.
- **Why was this segment flagged?** Each sensor's error divided by its threshold; past the
  dashed line means it triggered the flag.
- **Forecast vs measured:** what the models saw, what they forecast, and what happened.
- **Which sensors raise the alarms?** How often each sensor triggered a flag, inside and outside
  events.
- **Forecast accuracy (under More):** MAE and RMSE per sensor on the normal test windows, in each
  sensor's own units, the thresholds, and the hyperparameters each model was given.

**Task 1, bottom right.** How far each sensor moved during each confirmed anomaly (in standard
deviations of the normal run), and the anomalous run against the normal run.

**Controls.** Operating point, the sensor shown, zoom to one event, and (where some events are
unconfirmed) which events count. Every card opens larger from its corner button; the tables and
the plant diagram are under *More*.
""")


# streamlit keeps a chart's selection while its widget lives, so a dialog's
# chart starts from a clean selection each time it opens
if open_dialog:
    for key in ("dlg_timeline", "dlg_plant"):
        st.session_state.pop(key, None)
{
    "timeline": timeline_dialog, "why": why_dialog, "forecast": forecast_dialog, "alarms": alarms_dialog,
    "heatmap": heatmap_dialog, "compare": compare_dialog, "plant": plant_dialog, "events": events_dialog,
    "accuracy": accuracy_dialog, "overview": overview_dialog, "help": help_dialog,
}.get(open_dialog, lambda: None)()
