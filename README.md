# Stock Price Predictor

This project trains a model to predict next-day stock closing prices from historical OHLCV data.

## Features
- Downloads historical prices with `yfinance`
- Creates lag/rolling-window features
- Trains:
  - `LinearRegression`
  - `RandomForestRegressor` (optional, generally stronger baseline)
- Evaluates using MAE, RMSE, and R2
- Saves predictions to CSV

## Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```powershell
python train.py --ticker AAPL --start 2018-01-01 --end 2026-01-01 --model linear
python train.py --ticker AAPL --start 2018-01-01 --end 2026-01-01 --model random_forest
```

Outputs are written to `outputs/`.
