# StockLens: price explorer with an LSTM experiment

A Streamlit app that downloads prices for 11 stocks and cryptocurrencies with `yfinance` and charts them since 2015.

## Status

The price explorer works. **The forecast does not yet:** the LSTM is defined, but the app never trains it, so its numbers mean nothing. Training it, and testing it against a simple baseline, is the next step.

## Run it

```bash
git clone https://github.com/Shubhi-glitch/stockpredictionlstm.git
cd stockpredictionlstm
pip install streamlit yfinance tensorflow plotly pandas numpy
streamlit run app.py
```

Not investment advice.
