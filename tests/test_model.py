import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from model import WINDOW, make_windows, train_and_test  # noqa: E402


def test_each_window_is_followed_by_its_own_target():
    x, y = make_windows(np.arange(WINDOW + 3.0))
    assert len(x) == len(y) == 3
    assert x[0, :, 0].tolist() == list(range(WINDOW)) and y[0] == WINDOW


def test_held_out_days_line_up_with_the_prices():
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(rng.normal(0, 0.01, 400).cumsum()), pd.bdate_range("2020-01-01", periods=400))
    result = train_and_test(close, epochs=1)
    assert result.test.index[-1] == close.index[-1]
    assert np.allclose(result.test["actual"], close.loc[result.test.index])
    assert np.allclose(result.test["baseline"], close.shift(1).loc[result.test.index])
    assert result.next_close == pytest.approx(close.iloc[-1], rel=0.05)


def test_it_learns_a_pattern_that_is_really_there():
    returns = np.tile([0.02, -0.018], 300)
    close = pd.Series(100 * np.exp(returns.cumsum()), pd.bdate_range("2018-01-01", periods=600))
    result = train_and_test(close)
    assert result.lstm_error < 0.3 * result.baseline_error


def test_short_histories_are_refused():
    with pytest.raises(ValueError):
        train_and_test(pd.Series(range(1, 100)))
