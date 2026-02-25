import argparse
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class Metrics:
    mae: float
    rmse: float
    r2: float


def download_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    data = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if data.empty:
        raise ValueError(
            f"No data downloaded for ticker={ticker} between start={start} and end={end}"
        )
    return data


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    dataset = df.copy()
    dataset = dataset.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )

    dataset["return_1d"] = dataset["close"].pct_change()
    dataset["return_5d"] = dataset["close"].pct_change(periods=5)
    dataset["lag_1"] = dataset["close"].shift(1)
    dataset["lag_2"] = dataset["close"].shift(2)
    dataset["lag_3"] = dataset["close"].shift(3)
    dataset["rolling_mean_5"] = dataset["close"].rolling(window=5).mean()
    dataset["rolling_std_5"] = dataset["close"].rolling(window=5).std()
    dataset["rolling_mean_10"] = dataset["close"].rolling(window=10).mean()
    dataset["rolling_std_10"] = dataset["close"].rolling(window=10).std()

    # Target is next-day close price
    dataset["target"] = dataset["close"].shift(-1)
    dataset = dataset.dropna().copy()
    return dataset


def select_model(model_name: str):
    if model_name == "linear":
        return LinearRegression()
    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2,
        )
    raise ValueError("model must be one of: linear, random_forest")


def time_train_test_split(df: pd.DataFrame, test_size: float = 0.2):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    split_idx = int(len(df) * (1 - test_size))
    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError("Invalid split index; not enough data for train/test split")
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return Metrics(mae=mae, rmse=rmse, r2=r2)


def run_pipeline(
    ticker: str,
    start: str,
    end: str,
    model_name: str,
    test_size: float,
    output_dir: str,
) -> None:
    raw = download_data(ticker=ticker, start=start, end=end)
    dataset = build_features(raw)

    feature_cols = [
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "return_1d",
        "return_5d",
        "lag_1",
        "lag_2",
        "lag_3",
        "rolling_mean_5",
        "rolling_std_5",
        "rolling_mean_10",
        "rolling_std_10",
    ]

    train_df, test_df = time_train_test_split(dataset, test_size=test_size)

    x_train = train_df[feature_cols].values
    y_train = train_df["target"].values
    x_test = test_df[feature_cols].values
    y_test = test_df["target"].values

    model = select_model(model_name)
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    metrics = evaluate(y_test, preds)

    os.makedirs(output_dir, exist_ok=True)
    out_predictions = test_df[["close", "target"]].copy()
    out_predictions["prediction"] = preds
    out_predictions.to_csv(os.path.join(output_dir, f"{ticker}_{model_name}_predictions.csv"))

    print("Training complete")
    print(f"Ticker: {ticker}")
    print(f"Model: {model_name}")
    print(f"Train rows: {len(train_df)}, Test rows: {len(test_df)}")
    print(f"MAE:  {metrics.mae:.4f}")
    print(f"RMSE: {metrics.rmse:.4f}")
    print(f"R2:   {metrics.r2:.4f}")
    print(
        f"Saved predictions to: {os.path.join(output_dir, f'{ticker}_{model_name}_predictions.csv')}"
    )

    latest_row = dataset.iloc[[-1]][feature_cols].values
    next_day_prediction = model.predict(latest_row)[0]
    print(f"Predicted next close after latest row: {next_day_prediction:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a stock price prediction model.")
    parser.add_argument("--ticker", type=str, required=True, help="Ticker symbol, e.g. AAPL")
    parser.add_argument(
        "--start", type=str, required=True, help="Start date in YYYY-MM-DD format"
    )
    parser.add_argument("--end", type=str, required=True, help="End date in YYYY-MM-DD format")
    parser.add_argument(
        "--model",
        type=str,
        default="linear",
        choices=["linear", "random_forest"],
        help="Model type to train",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Fraction of data reserved for test set"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Directory for prediction outputs"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        model_name=args.model,
        test_size=args.test_size,
        output_dir=args.output_dir,
    )
