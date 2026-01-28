"""
Build all datasets used in the project:
- download stock prices
- combine stock CSVs
- create stock features
- prepare FinBERT fine-tuning data
- merge sentiment with stock features
"""

import os
import time
import ast

import numpy as np
import pandas as pd
import yfinance as yf

# Helper: paths

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "datasets")


# 1. Load stock data

def download_stock_data(
    ticker_file: str = "unique_news_tickers.csv",
    output_subdir="stock_data",
    start="2020-01-01",
    end="2023-12-31",
    throttle_sec=2,
):
    """
    Download daily stock prices for all tickers in `ticker_file`
    and save one CSV per ticker into `datasets/output_subdir`.
    """

    ticker_path = os.path.join(DATA_DIR, ticker_file)
    output_dir = os.path.join(DATA_DIR, output_subdir)
    os.makedirs(output_dir, exist_ok=True)

    tickers_df = pd.read_csv(ticker_path)
    tickers = tickers_df["Stock_symbol"].dropna().unique()
    print(f"Number of tickers in list: {len(tickers)}")

    for ticker in tickers:
        try:
            data = yf.download(ticker, start=start, end=end, progress=False)
            if not data.empty:
                filename = f"{ticker.replace('^', '')}.csv"
                filepath = os.path.join(output_dir, filename)
                data.to_csv(filepath)
                print(f"Saved data for {ticker} -> {filename}")
            else:
                print(f"No data available for {ticker}")
        except Exception as e:
            print(f"Error for {ticker}: {e}")
        time.sleep(throttle_sec)


# 2. Combine stock CSVs

def combine_stock_csvs(
    input_subdir="stock_data",
    output_file="all_stocks.csv",
    unique_tickers_file="unique_tickers.csv",
    drop_ticker="SVA",
):
    """
    Combine all per-ticker stock CSVs into one file and save unique tickers.
    """
    input_dir = os.path.join(DATA_DIR, input_subdir)
    output_path = os.path.join(DATA_DIR, output_file)
    unique_tickers_path = os.path.join(DATA_DIR, unique_tickers_file)

    all_data = []

    for filename in os.listdir(input_dir):
        if not filename.endswith(".csv"):
            continue

        stock_name = os.path.splitext(filename)[0]
        file_path = os.path.join(input_dir, filename)

        df = pd.read_csv(file_path, header=None, skiprows=3, usecols=[0, 1])
        df.columns = ["date", "close"]
        df["stock"] = stock_name
        all_data.append(df)

    combined = pd.concat(all_data, ignore_index=True)

    if drop_ticker is not None:
        combined = combined[combined["stock"] != drop_ticker]

    combined = combined.sort_values(by=["date", "stock"]).reset_index(drop=True)
    combined.to_csv(output_path, index=False)
    print(f"Done! Saved combined stocks as: {output_path}")

    unique_stocks = combined["stock"].unique()
    pd.DataFrame({"stock": unique_stocks}).to_csv(unique_tickers_path, index=False)
    print(f"Unique stock tickers saved as: {unique_tickers_path}")


# 3. Load & preprocess news / FinBERT data

def add_time_features(df):
    """Add cyclical date features so the model can learn time patterns."""
    df["date"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["date"].dt.weekday
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month

    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["dom_sin"] = np.sin(2 * np.pi * df["day_of_month"] / 31)
    df["dom_cos"] = np.cos(2 * np.pi * df["day_of_month"] / 31)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df

def preprocess_stock_features(
    input_file="all_stocks.csv",
    output_file="all_stocks_features.csv",
    min_days=1006,
):
    input_path = os.path.join(DATA_DIR, input_file)
    output_path = os.path.join(DATA_DIR, output_file)

    df = pd.read_csv(input_path)

    stock_counts = df["stock"].value_counts()
    valid_stocks = stock_counts[stock_counts >= min_days].index
    df = df[df["stock"].isin(valid_stocks)]

    tickers = df["stock"].unique()
    ticker_to_idx = {t: i for i, t in enumerate(tickers)}
    df["stock_idx"] = df["stock"].map(ticker_to_idx)

    df = add_time_features(df)
    df.to_csv(output_path, index=False)
    print(f"Saved dataset with features to {output_path}")


def prepare_finetune_finbert_data(
    sentfin_raw_file="SEntFiN-v1.1.csv",
    output_file="finBERT_finetune_dataset.csv",
):
    path = os.path.join(DATA_DIR, sentfin_raw_file)
    df = pd.read_csv(path)

    df["Sentiment"] = df["Decisions"].apply(
        lambda x: list(ast.literal_eval(x).values())[0]
    )
    df = df[["Title", "Sentiment"]].copy()

    label_map = {"positive": 0, "negative": 1, "neutral": 2}
    df["Label"] = df["Sentiment"].map(label_map)

    print(f"Unique labels: {df['Label'].unique()}")

    df = df[["Title", "Label"]]
    df = df.rename(columns={"Title": "text", "Label": "label"})

    out_path = os.path.join(DATA_DIR, output_file)
    df.to_csv(out_path, index=False)
    print(f"Saved dataset to finetune FinBERT to {out_path}")


# 4. Merge sentiment with stock features

def merge_stock_and_sentiment(
    stock_features_file="all_stocks_features.csv",
    classified_news_file="financial_news_data_2020_2023_classified.csv",
    output_file="stocks_and_sentiment_data.csv",
    sentiment_horizon_days=3,
):
    """
    Merge stock features with FinBERT sentiment and propagate sentiment forward for a few days.
    """
    stocks_path = os.path.join(DATA_DIR, stock_features_file)
    news_path = os.path.join(DATA_DIR, classified_news_file)
    output_path = os.path.join(DATA_DIR, output_file)

    stocks = pd.read_csv(stocks_path, parse_dates=["date"])
    news = pd.read_csv(news_path, parse_dates=["Date"])

    news = news.rename(
        columns={
            "Date": "date",
            "Stock_symbol": "stock",
            "Predicted_sentiment": "sentiment",
        }
    )

    # Map FinBERT sentiment labels: positive=1, negative=-1, neutral=0
    sentiment_map = {0: 1, 1: -1, 2: 0}
    news["sentiment"] = news["sentiment"].map(sentiment_map)

    news_daily = (
        news.groupby(["date", "stock"], as_index=False)
        .agg(sentiment=("sentiment", "mean"))
    )

    merged = pd.merge(stocks, news_daily, on=["date", "stock"], how="left")
    merged = merged.sort_values(["stock", "date"])

    merged["sentiment_3d"] = (
        merged.groupby("stock")["sentiment"]
        .apply(lambda s: s.replace(0, np.nan).ffill(limit=sentiment_horizon_days).fillna(0))
        .reset_index(level=0, drop=True)
    )

    merged["has_sentiment"] = (
        merged["sentiment"].notna() | (merged["sentiment_3d"] != 0)
    ).astype(float)

    total_rows = len(merged)
    missing_before = merged["sentiment"].isna().sum()
    nonmissing_before = merged["sentiment"].notna().sum()
    nonzero_after = (merged["sentiment_3d"] != 0).sum()

    print(f"Total rows: {total_rows:,}")
    print(f"Rows with any sentiment (before propagation): {nonmissing_before:,}")
    print(f"Missing sentiment before propagation: {missing_before:,}")
    print(f"Non-zero sentiment after propagation: {nonzero_after:,}")
    print(f"Increase in active sentiment days: {nonzero_after - nonmissing_before:,}\n")

    merged["sentiment"] = merged["sentiment"].fillna(0.0)

    true_count = merged["has_sentiment"].sum()
    false_count = len(merged) - true_count
    print(f"True values in has_sentiment: {int(true_count):,}")
    print(f"False values in has_sentiment: {int(false_count):,}")
    print(f"Percentage True: {true_count / len(merged) * 100:.2f}%")

    merged.to_csv(output_path, index=False)
    print(f"Saved merged dataset to '{output_path}'")

if __name__ == "__main__":
    # download_stock_data()
    # combine_stock_csvs()
    # preprocess_stock_features()
    # prepare_finetune_finbert_data()
    # merge_stock_and_sentiment()
    pass
