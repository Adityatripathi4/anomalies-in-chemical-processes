# Task 2: forecast-based anomaly detection

Two forecasters, trained on normal windows, flag 30 s segments whose forecast
error is unusually large. This file covers the 10 December milestone for OP31:
two trained models, MAE and thresholds per sensor, and the detection timeline.

## Running it

```bash
source .venv/bin/activate
pip install -r requirements-task2.txt      # torch is already in .venv
python task2_run.py OP31 --no-tune         # about 30 s, uses the settings below
python task2_run.py OP31                   # reruns the cross-validation first (about 10 min on CPU)
```

Everything lands in `results/task2/OP31/`. The PNG needs `kaleido`; without it
only `timeline.html` is written.

| File | What it does |
| --- | --- |
| `task2_starter.py` | The shared course pipeline, unchanged |
| `task2_models.py` | Model A (ridge), Model B (GRU), persistence reference |
| `task2_tuning.py` | Cross-validation on the training windows |
| `task2_evaluate.py` | Segment labels, precision/recall/F1, event recall and delay, RMSE |
| `task2_plot.py` | The detection timeline |
| `task2_run.py` | Runs all of the above for one OP |

## Shared pipeline (starter code)

The history is 180 s and the forecast is the next 30 s, with a 30 s stride.
Every fifth window of each normal run goes to the normal test set. The scaler is
fitted on the training rows only. A segment's score is the mean absolute
residual over its 30 s, kept separately for each sensor. Each sensor's threshold
is the 99.9th percentile of the normal test scores for that model. A segment is
flagged when any sensor's score exceeds its threshold.

## The two forecasters

Both models take the 180 × 11 history and predict the change from the last
reading for all 11 sensors at once (30 × 11). Over a run the temperatures climb
by up to 35 °C. Forecasting the change means a model does not have to learn
every temperature level the process passes through.

**Model A: ridge regression (linear, direct multi-step).** The history is
averaged in 60 s blocks and taken relative to the last reading. The last reading
is added, which gives 44 features. One linear map predicts all 330 outputs. Each
sensor has its own penalty, because ridge fits every output independently.
There is no intercept, so a strong penalty pulls the forecast towards repeating
the last reading.

| Sensor | FT703 | FT704 | FYI702 | PDI701 | PDI702 | PY23 | T703 | T705 | T709 | T711 | T712 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alpha | 1e3 | 3e3 | 1e3 | 1e3 | 1e3 | 300 | 1e4 | 1e6 | 3e4 | 3e4 | 3e4 |

**Model B: GRU (recurrent network).** The history is averaged into 10 s steps,
which gives 18 steps. A one-layer GRU with 64 units reads them, and a linear head
maps its last state to the 30 × 11 change. Each step's input is the readings
relative to the last reading. Training uses an L1 loss (it matches the MAE
score), Adam with lr 1e-3, weight decay 1e-4, batch size 32, 90 epochs, gradient
clipping at 1.0 and seed 0. The loss is *balanced per sensor*: each sensor's
target is divided by how much it typically moves in 30 s. Without this, the
noisy flow and pressure signals dominate the loss and the temperatures are
barely learned.

**Persistence** repeats the last reading. It is only a reference row.

## How the settings were chosen

Only `data.train` was used, because the normal test split is reserved for MAE
and thresholds. Each normal run's training windows were cut into 5 consecutive
blocks, and each fold held out one block per run. Any training window that
overlaps a held-out window was dropped ("purged"). The score is each sensor's
MAE divided by its persistence MAE, averaged over the 11 sensors. Every sensor
gets its own threshold, so each sensor should count equally here. A score below
1 beats persistence.

| | CV score |
| --- | --- |
| Model A, per-sensor alpha, 60 s blocks | 0.93 |
| Model B, all 8 balanced settings (hidden 32/64, 5/10 s steps, with/without level input) | 0.80–0.82 |
| Model B without per-sensor balancing | 0.97–0.98 |

The GRU settings differ by less than the spread between folds (sd ≈ 0.3), so
the lowest one was kept. Balancing is the setting that matters. The full grids
are in `tuning_model_a.csv` and `tuning_model_b.csv`.

## OP31 results

There are 423 training windows, 107 normal test windows and 416 anomalous
segments. The normal data comes from two normal runs.

**Forecast MAE on the normal test windows (original units)**

| Sensor | Model A | Model B | Persistence |
| --- | --- | --- | --- |
| FT703 | 0.0039 | **0.0035** | 0.0046 |
| FT704 | 0.0073 | **0.0055** | 0.0083 |
| FYI702 | 0.357 | **0.337** | 0.430 |
| PDI701 | 0.053 | **0.049** | 0.073 |
| PDI702 | 0.107 | **0.096** | 0.150 |
| PY23 | 0.671 | **0.619** | 1.028 |
| T703 | 0.036 | **0.019** | 0.037 |
| T705 | 0.084 | 0.084 | 0.083 |
| T709 | 0.049 | **0.041** | 0.049 |
| T711 | 0.052 | 0.051 | 0.053 |
| T712 | 0.053 | 0.053 | 0.053 |

**Thresholds (99.9th percentile of normal test segment scores)**

| Sensor | Model A | Model B |
| --- | --- | --- |
| FT703 | 0.0091 | 0.0096 |
| FT704 | 0.0225 | 0.0167 |
| FYI702 | 0.526 | 0.497 |
| PDI701 | 0.109 | 0.090 |
| PDI702 | 0.224 | 0.226 |
| PY23 | 2.71 | 2.56 |
| T703 | 0.085 | 0.056 |
| T705 | 2.58 | 2.57 |
| T709 | 0.183 | 0.130 |
| T711 | 0.786 | 0.792 |
| T712 | 1.61 | 1.65 |

**Detection on the anomalous run (two annotated cooling-water cuts on FYI702)**

| | Precision | Recall | F1 | Events found | First detection |
| --- | --- | --- | --- | --- | --- |
| Model A | 0.44 | 0.75 | 0.55 | 2 / 2 | +25 s, +8 s |
| Model B | 0.36 | 0.46 | 0.41 | 2 / 2 | +25 s, +8 s |
| Persistence | 0.33 | 0.52 | 0.40 | 2 / 2 | +25 s, +8 s |

Across GRU seeds 0–4, each sensor's MAE varies by less than 3 % and F1 stays
between 0.39 and 0.43.

## Observations for the meeting

1. **Both models catch both events at the earliest possible segment.**
   Segments end at :09 and :39. The first one ending inside each event is
   flagged, 25 s and 8 s after the annotated start. In both cases FYI702 is the
   sensor that fires.
2. **The better forecaster is the worse detector.** Model B has the lowest MAE
   on nearly every sensor, but its recall is 0.46 against 0.75 for Model A.
   Once the cooling-water flow is at 0, the GRU forecasts 0 too. It flags the
   drop and the restoration but not the 5 minutes in between. Model A has
   learned that FYI702 swings back to its recent average. One minute into the
   first cut, it still forecasts a mean of 2.1 while the flow reads 0. It keeps
   forecasting a recovery until the zeros fill its 180 s history, so it flags
   the first 3 minutes of each cut. A forecaster that adapts quickly to a new state hides sustained
   anomalies.
3. **False alarms cluster in the second half of the run.** After 11:35 the
   column heats up, T711/T712/T705 jump, and FT703, FT704 and PDI702 swing. Each
   model has 31 false alarms there, out of 54 (A) and 46 (B). Only 6 (A) and
   1 (B) fall in the 10 minutes after an event ends. FT703 and PDI702 trigger
   the most false alarms for both models.
4. **The 99.9th percentile is in practice the maximum.** With 107 normal test
   segments, it sits 89 % of the way from the second-largest score to the
   largest. One unusual normal segment therefore sets the bar. For T705, T711
   and T712 the bar is 0.8–2.6 °C, against an MAE of about 0.05–0.08 °C,
   because the normal run's heating jump falls in a test window. For T705
   (Model A), one segment ending at 16:59:44 in normal run 1 scores 2.8 °C.
   The next highest scores 0.5 °C.
5. **T705, T711 and T712 are only forecast as well as persistence.** These
   sensors sit flat for two hours and then jump, and nothing in a 180 s history
   predicts the jump. The models learned to repeat the last reading, and these
   sensors almost never flag.

## Still open for 17 December

- Interactive dashboard view. `forecasts.npz` and `detections_*.csv` hold what
  it needs, so the Streamlit app does not need torch.
- Short report and selected cases.
- Task 3: `python task2_run.py OP10` and so on for the other OPs. They have only
  one normal run each, so there are fewer training windows.
