"""A small LSTM for the next day's return, always compared with a baseline that needs no model."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

WINDOW = 20  # trading days the model looks back


@dataclass
class Result:
    test: pd.DataFrame  # actual, lstm and baseline price for each held-out day
    lstm_error: float  # mean absolute error in price
    baseline_error: float
    next_close: float


def make_windows(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each input is WINDOW returns; its target is the return right after them."""
    x = np.lib.stride_tricks.sliding_window_view(returns, WINDOW)
    return x[:-1, :, None], returns[WINDOW:]


def train_and_test(close: pd.Series, epochs: int = 30, seed: int = 0) -> Result:
    import tensorflow as tf

    close = close.dropna()
    if len(close) < 300:
        raise ValueError("At least 300 days of prices are needed")

    returns = np.log(close).diff().dropna().to_numpy()
    x, y = make_windows(returns)
    # Split by time. Shuffling would let the model learn from days after the ones it is tested on.
    train_end, val_end = int(len(x) * 0.70), int(len(x) * 0.85)
    mean, scale = returns[: train_end + WINDOW].mean(), returns[: train_end + WINDOW].std()
    x, target = (x - mean) / scale, (y - mean) / scale

    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([tf.keras.Input((WINDOW, 1)), tf.keras.layers.LSTM(16), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    model.fit(x[:train_end], target[:train_end], validation_data=(x[train_end:val_end], target[train_end:val_end]),
              epochs=epochs, batch_size=32, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

    def predict(windows):
        return model.predict(windows, verbose=0)[:, 0] * scale + mean

    actual = close.iloc[WINDOW + 1 + val_end:]
    yesterday = close.shift(1).loc[actual.index]
    test = pd.DataFrame({"actual": actual, "lstm": yesterday * np.exp(predict(x[val_end:])), "baseline": yesterday})
    latest = ((returns[-WINDOW:] - mean) / scale).reshape(1, WINDOW, 1)
    return Result(
        test=test,
        lstm_error=float((test["lstm"] - test["actual"]).abs().mean()),
        baseline_error=float((test["baseline"] - test["actual"]).abs().mean()),
        next_close=float(close.iloc[-1] * np.exp(predict(latest)[0])),
    )
