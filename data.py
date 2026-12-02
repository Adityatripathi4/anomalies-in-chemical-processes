# Loading the measurement files and the annotations.

import os

import pandas as pd
import streamlit as st

from anomaly_annotations import load_annotations

DATA_DIR = "batch_distillation_dataset"
DAY = pd.Timestamp("2000-01-01")

NORMAL_RUN = "train_normal_experiment_001.csv"
ANOMALOUS_RUN = "test_anormal_experiment_001.csv"


def run_path(op, filename):
    return DATA_DIR + "/" + op + "/measurements/" + filename


@st.cache_data
def load_run(path):
    df = pd.read_csv(path)
    df["offset"] = pd.to_timedelta(df["Time"])
    # dummy date so plotly draws a time axis
    df["clock"] = DAY + df["offset"]
    return df


@st.cache_data
def load_events(op):
    run = load_run(run_path(op, ANOMALOUS_RUN))
    return load_annotations(
        DATA_DIR + "/" + op + "/annotations/" + ANOMALOUS_RUN.replace(".csv", ".yaml"),
        op, run["offset"].iloc[0], run["offset"].iloc[-1])


def data_missing():
    return not os.path.isdir(DATA_DIR)
