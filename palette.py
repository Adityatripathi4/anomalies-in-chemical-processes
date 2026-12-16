# One colour system for the whole dashboard.
# The rule: the signal you are reading is never the same colour as the
# markings on top of it.

SIGNAL = "#5b8ff9"      # the sensor being looked at
ANOMALY = "#f08030"     # annotated anomalies, and anything marking them
NORMAL = "#8899aa"      # the normal run, shown for comparison
MARK = "#e05c5c"        # where a disturbance was applied

TEXT = "#d4dae3"
MUTED = "#828c9c"
EDGE = "#4e5668"
BASE = "#232832"        # fill of a drawn vessel
GLOW = "#3a2a1c"        # fill of a selected one

MODEL_A = "#9b87f5"     # Task 2, Model A (LSTM): its detections and forecasts
MODEL_B = "#26b5a0"     # Task 2, Model B (TCN)
MODEL_C = "#e86aa6"     # Task 2, Model C (Transformer), the extra comparison

CHART_HEIGHT = 380      # every chart unless it has a reason to differ

ACCENT = ANOMALY        # what "selected" looks like in the plant drawing
