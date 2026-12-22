from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import train_and_test

TICKERS = ["AAPL", "GOOG", "MSFT", "NVDA", "TSLA", "META", "AMZN", "JPM", "GME", "BTC-USD", "ETH-USD"]
SAMPLE = "AAPL sample, 2012 to 2017 (works offline)"

st.set_page_config(page_title="StockLens", layout="wide")
st.title("StockLens")
st.write("Explore a price history, then see whether an LSTM can beat the simplest guess: tomorrow's price equals today's.")


@st.cache_data(ttl=3600, show_spinner="Loading prices")
def load(choice: str) -> pd.Series:
    if choice == SAMPLE:
        df = pd.read_csv(Path(__file__).with_name("AAPL.csv"), parse_dates=["Date"], index_col="Date")
        return df["Close"]
    import yfinance as yf

    df = yf.download(choice, start="2015-01-01", end=date.today().isoformat(), progress=False, auto_adjust=True)
    return df["Close"].squeeze().dropna()


@st.cache_data(show_spinner="Training and testing, about a minute")
def evaluate(close: pd.Series):
    result = train_and_test(close)
    return result.test, result.lstm_error, result.baseline_error, result.next_close


def chart(lines: dict[str, pd.Series], title: str) -> None:
    fig = go.Figure([go.Scatter(x=s.index, y=s, name=name) for name, s in lines.items()])
    fig.update_layout(title=title, yaxis_title="Price", hovermode="x unified")
    st.plotly_chart(fig)


choice = st.selectbox("Prices", [SAMPLE, *TICKERS])
try:
    close = load(choice)
except Exception as exc:  # yfinance raises many kinds of errors when the service is busy
    st.error(f"Prices for {choice} could not be loaded ({type(exc).__name__}). Try the sample.")
    st.stop()
if close.empty:
    st.error(f"No prices came back for {choice}. Try the sample.")
    st.stop()

chart({"Close": close}, f"Closing price: {choice}")

if st.button("Train and test the LSTM"):
    try:
        test, lstm_error, baseline_error, next_close = evaluate(close)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    a, b, c = st.columns(3)
    a.metric("LSTM, average error", f"{lstm_error:.3f}")
    b.metric("Baseline, average error", f"{baseline_error:.3f}")
    c.metric("LSTM's next close", f"{next_close:.2f}")
    if lstm_error < 0.98 * baseline_error:
        st.success("The LSTM did better on the held-out days. One test period is not proof, so check other dates.")
    else:
        st.info("The LSTM is no better than assuming the price stays the same. That is the usual result for daily prices.")
    chart({"Actual": test["actual"], "LSTM": test["lstm"]}, "Held-out days the model never saw")
st.caption("A learning project. Not investment advice.")
