# StockLens: can an LSTM beat "tomorrow equals today"?

[![tests](https://github.com/Shubhi-glitch/stockpredictionlstm/actions/workflows/tests.yml/badge.svg)](https://github.com/Shubhi-glitch/stockpredictionlstm/actions/workflows/tests.yml)

A Streamlit app to explore prices, train a small LSTM on them, and compare it with the simplest possible guess.

## Result

Apple, tested on 186 trading days from December 2016 to September 2017 that the model never saw:

| Method | Average error |
|---|---|
| Tomorrow's price equals today's | $1.035 |
| LSTM on the last 20 daily returns | $1.033 |

**No real difference.**

![The LSTM line follows the real price, one day behind](docs/result.png)

A price chart from this LSTM looks impressive, because it follows the real line closely. So does the guess that needs no model at all. That is why the app always shows both.

## How it is tested fairly

- Data is split by time, so the model never learns from the future
- It predicts returns, not prices, and is scaled using training data only
- A test confirms that the LSTM does learn when a real pattern exists

The first version of this app drew forecasts for up to four years from a network that was never trained. This version replaces it.

## Run it

```bash
git clone https://github.com/Shubhi-glitch/stockpredictionlstm.git
cd stockpredictionlstm
pip install -r requirements.txt
streamlit run app.py
```

Choose the Apple sample to work offline, or one of 11 live stocks and cryptocurrencies. `web-mockup/` holds early page designs.

Not investment advice. The rebuilt version was made with help from Claude.
