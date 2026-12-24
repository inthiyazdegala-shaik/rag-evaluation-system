# VoltMind — EV Charging Load Forecasting (Prototype)

A working prototype that predicts EV charging demand across multiple stations and
recommends how to spread charging out to avoid overloading the grid.

## What's included

```
voltmind/
├── data/
│   ├── raw/generate_data.py        # synthetic data generator (swap for real logs later)
│   └── processed/synthetic_ev_data.csv
├── model/
│   ├── train.py                    # trains a RandomForest per station
│   ├── predict.py                  # forecasts next 24h + detects overload hours
│   └── *_model.pkl                 # trained models (one per station)
├── outputs/
│   ├── forecast_24h.json           # 24h forecast + alerts, feeds the dashboard
│   └── *_predictions.csv           # backtest predictions per station
├── frontend/
│   └── dashboard.html              # visual dashboard (open directly in a browser)
└── requirements.txt
```

## How it works

1. **`generate_data.py`** simulates 60 days of hourly charging demand across 5 stations,
   with realistic morning/evening peaks, weekend dampening, and noise. Replace this file's
   output with real station logs (e.g. ACN-Data, ChargePoint exports) when you have them —
   everything downstream stays the same as long as columns match.

2. **`train.py`** builds lag features (1h, 2h, 3h, 24h, 168h/1-week ago) + time features
   (hour, day of week, weekend flag), then trains a RandomForestRegressor per station.
   MAE is roughly 2-2.5 kW per station on held-out data — good enough for a prototype.

3. **`predict.py`** forecasts the next 24 hours iteratively (each hour's prediction feeds
   the next), sums load across all stations, and flags any hour where total predicted
   demand exceeds an assumed grid capacity (130 kW). For each overload hour it suggests
   which station to shift load away from.

4. **`dashboard.html`** is a self-contained visual — total load vs. capacity line, overload
   alerts, and per-station mini-charts. No server needed, just open it in a browser.

## Running it yourself

```bash
pip install pandas numpy scikit-learn joblib
python3 data/raw/generate_data.py   # generates synthetic_ev_data.csv
python3 model/train.py              # trains + saves models
python3 model/predict.py            # generates forecast_24h.json
```

Then open `frontend/dashboard.html` in a browser.

## Upgrading from prototype to production

- Swap synthetic data for real station logs (ACN-Data / Caltech, or your own charging network's API)
- Swap RandomForest for an LSTM/small Transformer in PyTorch if you want to capture longer
  seasonal patterns (the folder structure already has a `model/` slot for this)
- Add a FastAPI backend (`backend/app.py`) to serve `predict.py`'s output live instead of
  as a static JSON file
- Add SHAP for explainability — useful if you're presenting to non-technical stakeholders
  ("why is the model predicting a spike at 7pm?")

## Results (5 questions)
- Context precision: 1.00
- Context recall: 1.00
- Faithfulness: 1.00
- Answer relevancy: 0.83
