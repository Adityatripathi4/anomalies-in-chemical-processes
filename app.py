# Catching Anomalies in a Distillation Column.
# One page: highlights across the top, the plant on the left, the anomalies
# and the sensor responses in the middle. A switch in the rail turns the
# middle into the Task 2 view (detection.py): which events each forecasting
# model detects, and when.
# Run with: streamlit run app.py

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import plant
from anomaly_annotations import OPS, SENSOR_LABELS, SENSORS
import detection
from data import ANOMALOUS_RUN, DAY, NORMAL_RUN, data_missing, load_events, load_run, run_path
from impact import headline, impact_matrix
from palette import ANOMALY, EDGE, NORMAL, SIGNAL

st.set_page_config(page_title="Catching Anomalies in a Distillation Column",
                   page_icon=":material/science:", layout="wide")

st.html("""
<style>
[data-testid="stMainBlockContainer"] { padding-top: 4rem !important; }
[data-testid="stMetricValue"] { font-size: 1.9rem; }
</style>
""")

if data_missing():
    st.error("Could not find the folder batch_distillation_dataset next to app.py.")
    st.stop()

# a sensor chosen by clicking the diagram. streamlit ignores a selectbox's
# index once the widget has stored state, so the value is applied here,
# before the widget is built, which is the only moment it can be set
if "pending_sensor" in st.session_state:
    st.session_state["sensor"] = st.session_state.pop("pending_sensor")


def last_click(state):
    """What was clicked in the diagram. Plotly returns customdata either bare
    or wrapped in a one-element list, so both are unwrapped here."""
    if not state:
        return ""
    selection = state.get("selection") if hasattr(state, "get") else getattr(state, "selection", None)
    points = (selection or {}).get("points") or []
    if not points:
        return ""
    value = points[-1].get("customdata", "")
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return str(value)


rail, main = st.columns([1, 3], gap="medium")


# ------------------------------------------------------------------ the rail

with rail:
    st.markdown("#### The plant")
    op = st.selectbox("Operating point", OPS, key="op")
    view = st.radio("View", ["Anomalies", "Model detections"], key="view", horizontal=True,
                    help="Anomalies: how the sensors react to each annotated disturbance. "
                         "Model detections: which events the two forecasting models flag, and when.")

    events = load_events(op)
    confirmed = events[events["confirmed"]]
    spans = confirmed.groupby("event_id").agg(
        start=("start", "min"), end=("end", "max"), category=("category", "first"),
        sensors=("sensors", "first"), perturbation=("perturbation", "first"),
        source_labels=("source_labels", "first"), intervals=("interval", "size"))

    picked = st.session_state.get("plant_pick", "")
    selected_unit = picked[5:] if picked.startswith("unit:") else None
    selected_sensor = picked[7:] if picked.startswith("sensor:") else None

    sources = []
    for value in confirmed["source_ids"]:
        sources += [s.strip() for s in value.split(",") if s.strip()]
    marked = plant.disturbance_units(sources)

    event = st.plotly_chart(
        plant.figure(selected_unit, selected_sensor, marked, tall=True),
        key="plant", on_select="rerun", selection_mode="points",
        config={"displayModeBar": False}, width="stretch")

    clicked = last_click(event)
    if clicked and clicked != picked:
        st.session_state["plant_pick"] = clicked
        # point the charts at what was clicked: the sensor itself, or the
        # first sensor of the unit
        if clicked.startswith("sensor:"):
            st.session_state["pending_sensor"] = clicked[7:]
        else:
            on_unit = plant.UNITS.get(clicked[5:], {}).get("sensors") or []
            if on_unit:
                st.session_state["pending_sensor"] = on_unit[0]
        st.rerun()

    st.caption("Red dots are where a disturbance was applied. Click a unit or a "
               "sensor to filter the charts.")
    if picked and st.button("Clear selection", width="stretch"):
        st.session_state.pop("plant_pick", None)
        st.session_state.pop("plant", None)
        st.rerun()


# ------------------------------------------------------------------ the page

with main:
    if view == "Model detections":
        detection.render(op, selected_sensor)
        st.stop()

    st.title("Catching Anomalies in a Distillation Column")
    st.caption("How the sensors react when a disturbance is applied, across six "
               "operating points of a batch distillation.")

    numbers = headline(op)
    matrix = impact_matrix(op)

    tiles = st.columns(5)
    tiles[0].metric("Anomalies", numbers["events"],
                    delta=(str(numbers["unconfirmed"]) + " unconfirmed")
                    if numbers["unconfirmed"] else None, delta_color="off")
    tiles[1].metric("Time intervals", numbers["intervals"])
    tiles[2].metric("Run affected", str(round(100 * numbers["share"])) + " %",
                    help="Share of the anomalous run that is inside an annotated "
                         "anomaly. At 100 % the run has no normal stretch at all, "
                         "so there is nothing to compare against within it.")
    tiles[3].metric("Sensors reacting", str(numbers["reacting"]) + " of 11",
                    help="Sensors that moved more than 2 standard deviations "
                         "during at least one anomaly.")
    tiles[4].metric("Strongest response", numbers["worst_sensor"],
                    delta=str(round(numbers["worst_value"], 1)) + " sd",
                    delta_color="off")

    if selected_sensor:
        home = plant.sensor_unit(selected_sensor)
        where = (", on " + plant.UNITS[home]["label"] + " - "
                 + plant.UNITS[home]["name"]) if home else ""
        st.info("**" + selected_sensor + "** - " + SENSOR_LABELS[selected_sensor]
                + where + ".", icon=":material/sensors:")
    elif selected_unit:
        st.info("**" + plant.UNITS[selected_unit]["label"] + "** - "
                + plant.UNITS[selected_unit]["name"] + ". Sensors here: "
                + ", ".join(plant.UNITS[selected_unit]["sensors"]) + ".",
                icon=":material/category:")


    # how every sensor responded to every anomaly ---------------------------

    grid, side = st.columns([2, 1], gap="medium")

    with grid:
        st.markdown("###### How did each sensor respond to each anomaly?")
        if matrix.empty:
            st.write("No confirmed anomalies at this operating point.")
        else:
            shown = matrix.copy()
            limit = float(np.nanpercentile(shown.abs().to_numpy(), 95)) or 1.0
            heat = go.Figure(go.Heatmap(
                z=shown.to_numpy(), x=list(shown.columns),
                y=[i.replace("TA001", " ") for i in shown.index],
                zmid=0, zmin=-limit, zmax=limit,
                colorscale=[[0, "#4a6fa5"], [0.5, "#1b1f27"], [1, ANOMALY]],
                text=shown.round(1).to_numpy(), texttemplate="%{text}",
                textfont=dict(size=10),
                hovertemplate="%{x} during %{y}<br>%{z:.1f} sd<extra></extra>",
                colorbar=dict(title="sd", thickness=10, len=0.8)))
            chosen = [selected_sensor] if selected_sensor else (
                plant.UNITS[selected_unit]["sensors"] if selected_unit else [])
            outlines = [
                dict(type="rect", xref="x", yref="paper",
                     x0=list(shown.columns).index(name) - 0.5,
                     x1=list(shown.columns).index(name) + 0.5, y0=0, y1=1,
                     line=dict(color=ANOMALY, width=2), fillcolor="rgba(0,0,0,0)")
                for name in chosen if name in list(shown.columns)]
            heat.update_layout(shapes=outlines,
                               height=70 + 34 * len(shown), margin=dict(l=0, r=0, t=6, b=0),
                               paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)",
                               xaxis=dict(side="top", tickfont=dict(size=11),
                                          automargin=True),
                               yaxis=dict(tickfont=dict(size=11), autorange="reversed",
                                          automargin=True))
            st.plotly_chart(heat, width="stretch", config={"displayModeBar": False})
            st.caption("The furthest each sensor moved during the anomaly, against "
                       "the five minutes before it, in standard deviations of that "
                       "sensor in the normal run. Orange is up, blue is down.")

    with side:
        st.markdown("###### Which anomalies, and where?")
        if not matrix.empty:
            order = matrix.abs().max(axis=1).sort_values(ascending=False)
            bars = go.Figure(go.Bar(
                x=order.to_numpy(), y=[i.replace("TA001", " ") for i in order.index],
                orientation="h", marker_color=ANOMALY,
                text=[f"{v:.0f}" for v in order], textposition="outside",
                hovertemplate="%{y}: %{x:.1f} sd<extra></extra>"))
            bars.update_layout(height=70 + 34 * len(order), margin=dict(l=0, r=10, t=6, b=0),
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               xaxis=dict(title="strongest response (sd)",
                                          showgrid=True, gridcolor=EDGE,
                                          automargin=True),
                               yaxis=dict(autorange="reversed", tickfont=dict(size=11),
                                          automargin=True))
            st.plotly_chart(bars, width="stretch", config={"displayModeBar": False})

            table = spans.reset_index()[["event_id", "category", "intervals"]]
            table["minutes"] = ((spans["end"] - spans["start"]).dt.total_seconds() / 60).round(1).to_numpy()
            st.dataframe(table.rename(columns={"event_id": "Anomaly", "category": "Type",
                                               "intervals": "Intervals", "minutes": "Minutes"}),
                         width="stretch", hide_index=True, height=min(260, 40 + 35 * len(table)))


    # one anomaly, close up --------------------------------------------------

    st.markdown("###### What happened during one anomaly?")

    if st.session_state.get("anomaly") not in list(spans.index):
        st.session_state.pop("anomaly", None)

    chooser, sensor_choice = st.columns([2, 2])
    anomaly = chooser.selectbox(
        "Anomaly", list(spans.index), key="anomaly",
        format_func=lambda e: e + "  (" + spans.loc[e, "category"] + ")") if len(spans) else None

    if anomaly:
        row = spans.loc[anomaly]
        ranked = matrix.loc[anomaly].abs().sort_values(ascending=False)
        default = selected_sensor if selected_sensor in SENSORS else ranked.index[0]
        sensor = sensor_choice.selectbox(
            "Sensor", SENSORS, index=SENSORS.index(default), key="sensor",
            format_func=lambda s: s + " - " + SENSOR_LABELS[s])

        anomalous = load_run(run_path(op, ANOMALOUS_RUN))
        normal = load_run(run_path(op, NORMAL_RUN))
        pad = pd.Timedelta("5min")
        window = anomalous[anomalous["offset"].between(row["start"] - pad, row["end"] + pad)]

        close, compare = st.columns([3, 2], gap="medium")

        with close:
            figure = go.Figure()
            figure.add_trace(go.Scatter(x=window["clock"], y=window[sensor], mode="lines",
                                        line=dict(color=SIGNAL, width=1.4), name=sensor))
            for _, part in confirmed[confirmed["event_id"] == anomaly].iterrows():
                figure.add_vrect(x0=DAY + part["start"], x1=DAY + part["end"],
                                 fillcolor=ANOMALY, opacity=0.22, line_width=0, layer="below")
            figure.update_layout(height=250, margin=dict(l=0, r=0, t=6, b=0),
                                 paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                 showlegend=False, hovermode="x unified",
                                 yaxis_title=sensor, xaxis_title=None)
            figure.update_xaxes(tickformat="%H:%M:%S", showgrid=False, automargin=True)
            figure.update_yaxes(showgrid=True, gridcolor=EDGE, automargin=True)
            st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
            st.caption(row["perturbation"][:160] if row["perturbation"] else "")

        with compare:
            both = go.Figure()
            # anomalous first, normal over it: the reference line has to stay
            # visible where the two runs sit on top of each other
            for name, run, colour in [("anomalous", anomalous, SIGNAL), ("normal", normal, NORMAL)]:
                minutes = (run["offset"] - run["offset"].iloc[0]).dt.total_seconds() / 60
                both.add_trace(go.Scatter(x=minutes, y=run[sensor], mode="lines",
                                          name=name, line=dict(color=colour, width=1)))
            both.update_layout(height=250, margin=dict(l=0, r=0, t=6, b=0),
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               hovermode="x unified", yaxis_title=sensor,
                               xaxis_title="minutes since start of run",
                               legend=dict(orientation="h", y=1.18, x=0))
            both.update_xaxes(showgrid=False, automargin=True)
            both.update_yaxes(showgrid=True, gridcolor=EDGE, automargin=True)
            st.plotly_chart(both, width="stretch", config={"displayModeBar": False})
            st.caption("Whole runs, both starting at zero. Lines apart the whole way "
                       "differ at run level, not only during the anomaly.")
