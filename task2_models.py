# The forecasters for Task 2, plus the persistence reference.
#
# Every model takes X shaped (windows, 180, 11) and returns forecasts shaped
# (windows, 30, 11), in the scaled units that task2_starter produces.
# The trained models predict the change from the last observed reading
# rather than the reading itself. The temperatures climb by up to 35 °C over
# a run, so forecasting the change keeps the models from having to learn
# every level the process passes through.
#
# Model A  LSTMForecaster  a recurrent network that reads the history step by step
# Model B  TCNForecaster   a temporal convolutional network over the same history
# Model C  TransformerForecaster  self-attention over the same history; tried
#          after A and B, run by task2_transformer.py
#
# RidgeForecaster and GRUForecaster are the first pair that was tried for
# OP31. They are kept for comparison and are not used by task2_run.py.

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from task2_starter import HISTORY, HORIZON


def last_reading(X):
    return X[:, -1, :]


class PersistenceForecaster:
    """Reference only: repeat the last reading for the next 30 s."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.repeat(last_reading(X)[:, None, :], HORIZON, axis=1)


class RidgeForecaster:
    """Ridge regression from the history to all 30 x 11 future steps.

    The 180 s history is averaged in blocks of `pool` seconds, taken relative
    to the last reading, and the last reading itself is added as a feature.
    A linear map then predicts every future step of every sensor at once, so
    the sensors can inform each other.

    `alpha` is the ridge penalty. It can be one number, or one per sensor:
    the outputs of a ridge model are fitted independently, so the noisy flows
    and the smooth temperatures can each get the amount of smoothing that
    suits them. There is no intercept on the predicted change, so a large
    penalty shrinks the model towards repeating the last reading, which is a
    strong forecast for the slow temperatures.
    """

    def __init__(self, alpha=1000.0, pool=30):
        if HISTORY % pool:
            raise ValueError(f"pool must divide {HISTORY}")
        self.alpha = alpha
        self.pool = pool

    def _features(self, X):
        n, steps, sensors = X.shape
        last = last_reading(X)
        relative = X - last[:, None, :]
        blocks = relative.reshape(n, steps // self.pool, self.pool, sensors).mean(axis=2)
        return np.concatenate([blocks.reshape(n, -1), last], axis=1).astype(np.float64)

    def fit(self, X, y):
        self.n_sensors = X.shape[2]
        features = self._features(X)
        change = (y - last_reading(X)[:, None, :]).reshape(len(y), -1).astype(np.float64)

        # standardise the features so one penalty suits all of them
        self.feature_mean = features.mean(axis=0)
        self.feature_scale = features.std(axis=0)
        self.feature_scale[self.feature_scale == 0] = 1.0
        features = (features - self.feature_mean) / self.feature_scale

        # one eigendecomposition serves every penalty
        values, vectors = np.linalg.eigh(features.T @ features)
        projected = vectors.T @ (features.T @ change)
        alphas = np.broadcast_to(np.asarray(self.alpha, dtype=np.float64), (self.n_sensors,))
        column_alpha = np.tile(alphas, HORIZON)  # columns run step by step, sensors fastest
        self.weights = vectors @ (projected / (values[:, None] + column_alpha[None, :]))
        return self

    def predict(self, X):
        features = (self._features(X) - self.feature_mean) / self.feature_scale
        change = features @ self.weights
        return last_reading(X)[:, None, :] + change.reshape(len(X), HORIZON, -1)


class _RecurrentNet(nn.Module):
    """A GRU or LSTM over the history; its last state feeds a linear head."""

    def __init__(self, cell, n_inputs, n_sensors, hidden, layers, dropout):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn(n_inputs, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, HORIZON * n_sensors)
        self.n_sensors = n_sensors

    def forward(self, inputs):
        _, state = self.rnn(inputs)
        if isinstance(state, tuple):  # an LSTM returns (hidden state, cell state)
            state = state[0]
        return self.head(state[-1]).view(-1, HORIZON, self.n_sensors)


class _CausalBlock(nn.Module):
    """Two dilated causal convolutions with a residual connection. Causal
    means each output step only sees the current and earlier input steps."""

    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):  # x: (batch, channels, time)
        h = self.dropout(torch.relu(self.conv1(F.pad(x, (self.pad, 0)))))
        h = self.dropout(torch.relu(self.conv2(F.pad(h, (self.pad, 0)))))
        return torch.relu(h + self.skip(x))


class _TCNNet(nn.Module):
    """Causal blocks with dilations 1, 2, 4, ... are stacked until the last
    output step can see the whole history. That last step feeds a linear head."""

    def __init__(self, n_inputs, n_sensors, channels, kernel, steps, dropout):
        super().__init__()
        blocks, c_in, dilation, reach = [], n_inputs, 1, 1
        while reach < steps:
            blocks.append(_CausalBlock(c_in, channels, kernel, dilation, dropout))
            reach += 2 * (kernel - 1) * dilation
            c_in, dilation = channels, dilation * 2
        self.blocks = nn.Sequential(*blocks)
        self.receptive_field = reach
        self.head = nn.Linear(channels, HORIZON * n_sensors)
        self.n_sensors = n_sensors

    def forward(self, inputs):  # inputs: (batch, time, features)
        h = self.blocks(inputs.transpose(1, 2))
        return self.head(h[:, :, -1]).view(-1, HORIZON, self.n_sensors)


class _NeuralForecaster:
    """Training and prediction shared by the neural forecasters.

    The history is first averaged in blocks of `pool` seconds (10 s gives 18
    steps), which smooths the sensor noise and makes training quicker. Each
    step gives the network the readings relative to the last reading and, if
    `use_level` is set, the scaled readings themselves, so it can tell which
    phase of the run it is in. `hidden` is the number of units (recurrent
    models) or channels per layer (TCN).

    With `balance` set, each sensor's target change is divided by how much
    that sensor typically moves in 30 s (its persistence error on the
    training windows). Without it, the noisy flow and pressure signals
    dominate the loss and the smooth temperatures are barely learned.
    """

    def __init__(self, hidden=64, use_level=False, pool=10, balance=True, dropout=0.0, epochs=100,
                 lr=1e-3, weight_decay=1e-4, batch_size=32, seed=0, device="cpu"):
        if HISTORY % pool:
            raise ValueError(f"pool must divide {HISTORY}")
        self.hidden = hidden
        self.use_level = use_level
        self.pool = pool
        self.balance = balance
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.seed = seed
        self.device = device

    def _build(self, n_inputs, n_sensors):
        raise NotImplementedError

    def _inputs(self, X):
        n, steps, sensors = X.shape
        blocks = X.reshape(n, steps // self.pool, self.pool, sensors).mean(axis=2)
        relative = blocks - last_reading(X)[:, None, :]
        parts = [relative, blocks] if self.use_level else [relative]
        return torch.as_tensor(np.concatenate(parts, axis=2), dtype=torch.float32, device=self.device)

    def fit(self, X, y, X_val=None, y_val=None, eval_every=10):
        """Train with an L1 loss, which matches the MAE used for scoring.
        If validation windows are given, the validation MAE of each sensor
        (scaled units) is recorded every `eval_every` epochs in
        self.val_history, so the epoch count can be chosen."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        inputs = self._inputs(X)
        change = y - last_reading(X)[:, None, :]
        self.change_scale = np.ones(X.shape[2], dtype=np.float32)
        if self.balance:
            self.change_scale = np.abs(change).mean(axis=(0, 1)).astype(np.float32)
        change = torch.as_tensor(change / self.change_scale, dtype=torch.float32, device=self.device)
        self.net = self._build(inputs.shape[2], X.shape[2]).to(self.device)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.L1Loss()

        self.val_history = []
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            order = rng.permutation(len(inputs))
            for start in range(0, len(order), self.batch_size):
                batch = torch.as_tensor(order[start:start + self.batch_size], device=self.device)
                optimiser.zero_grad()
                loss = loss_fn(self.net(inputs[batch]), change[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimiser.step()
            if X_val is not None and epoch % eval_every == 0:
                self.val_history.append((epoch, np.abs(self.predict(X_val) - y_val).mean(axis=(0, 1))))
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            change = self.net(self._inputs(X)).cpu().numpy()
        return last_reading(X)[:, None, :] + change * self.change_scale


class LSTMForecaster(_NeuralForecaster):
    """Model A. An LSTM reads the history step by step, and a linear head
    turns its final hidden state into the 30 x 11 change from the last
    reading."""

    def __init__(self, layers=1, **settings):
        super().__init__(**settings)
        self.layers = layers

    def _build(self, n_inputs, n_sensors):
        return _RecurrentNet("lstm", n_inputs, n_sensors, self.hidden, self.layers, self.dropout)


class TCNForecaster(_NeuralForecaster):
    """Model B. A temporal convolutional network: stacked causal convolutions
    whose dilation doubles at each block, so the last output step sees the
    whole history. A linear head turns that step into the 30 x 11 change from
    the last reading. Unlike the LSTM it has no memory that runs through time;
    it looks at the history through fixed filters."""

    def __init__(self, kernel=3, **settings):
        super().__init__(**settings)
        self.kernel = kernel

    def _build(self, n_inputs, n_sensors):
        return _TCNNet(n_inputs, n_sensors, self.hidden, self.kernel, HISTORY // self.pool, self.dropout)


class GRUForecaster(_NeuralForecaster):
    """A GRU in place of the LSTM (first pair tried; kept for comparison)."""

    def __init__(self, layers=1, **settings):
        super().__init__(**settings)
        self.layers = layers

    def _build(self, n_inputs, n_sensors):
        return _RecurrentNet("gru", n_inputs, n_sensors, self.hidden, self.layers, self.dropout)


class _TransformerNet(nn.Module):
    """Self-attention over the pooled history. Each step is projected to
    d_model numbers and a learned position embedding is added, so the
    network knows the order of the steps. The encoder lets every step look at
    every other one, and the last step's output feeds a linear head."""

    def __init__(self, n_inputs, n_sensors, d_model, heads, layers, steps, dropout):
        super().__init__()
        self.embed = nn.Linear(n_inputs, d_model)
        self.position = nn.Parameter(torch.randn(1, steps, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, HORIZON * n_sensors)
        self.n_sensors = n_sensors

    def forward(self, inputs):  # inputs: (batch, time, features)
        h = self.encoder(self.embed(inputs) + self.position)
        return self.head(self.norm(h[:, -1])).view(-1, HORIZON, self.n_sensors)


class TransformerForecaster(_NeuralForecaster):
    """Model C. A small Transformer encoder (two layers, four attention
    heads, `hidden` = d_model) over the same pooled history and inputs as
    Models A and B, predicting the same 30 x 11 change from the last reading."""

    def __init__(self, heads=4, layers=2, **settings):
        super().__init__(**settings)
        self.heads = heads
        self.layers = layers

    def _build(self, n_inputs, n_sensors):
        return _TransformerNet(n_inputs, n_sensors, self.hidden, self.heads, self.layers,
                               HISTORY // self.pool, self.dropout)
