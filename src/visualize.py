"""
Visualize stock prices and StockTransformer predictions across folds.

Creates:
- a stock price plot for a few example tickers
- an aggregate plot of model predictions vs. actuals across folds
- per-fold plots comparing baseline and sentiment models.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# Stock price plot for a few tickers

input_file = os.path.join("..", "datasets", "all_stocks.csv")
df = pd.read_csv(input_file)
df["date"] = pd.to_datetime(df["date"])

selected_tickers = ["AAPL", "MSFT", "GOOGL", "NVDA"]
df_filtered = df[df["stock"].isin(selected_tickers)]

plt.figure(figsize=(10, 6))
for ticker in selected_tickers:
    stock_data = df_filtered[df_filtered["stock"] == ticker]
    plt.plot(stock_data["date"], stock_data["close"], label=ticker)

plt.title("Stock Closing Prices Over Time", fontsize=18, fontweight="bold")
plt.xlabel("Date", fontsize=14)
plt.ylabel("Close Price (USD)", fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# All folds – baseline vs sentiment predictions

base_path = os.path.join("..", "results")
file_model1 = os.path.join(base_path, "timeseries_all_folds_predictions.csv")
file_model2 = os.path.join(base_path, "sentiment_all_folds_predictions.csv")

df1 = pd.read_csv(file_model1, parse_dates=["date"])
df2 = pd.read_csv(file_model2, parse_dates=["date"])

df1["model"] = "Baseline"
df2["model"] = "Sentiment"
df_all = pd.concat([df1, df2], ignore_index=True)

df_mean = (
    df_all.groupby(["model", "fold", "date"])[["actual", "predicted"]]
    .mean()
    .reset_index()
)

plt.figure(figsize=(10, 5))

for model_name, df_model in df_mean.groupby("model"):
    df_model_mean = df_model.groupby("date")[["predicted"]].mean().reset_index()
    plt.plot(
        df_model_mean["date"],
        df_model_mean["predicted"],
        label=f"{model_name} - Predicted",
        linewidth=1.4,
    )

df_actual_mean = df_mean.groupby("date")["actual"].mean().reset_index()
plt.plot(
    df_actual_mean["date"],
    df_actual_mean["actual"],
    color="black",
    linewidth=0.9,
    linestyle="--",
    label="Actual",
)

fold_starts = []
for fold, df_fold in df_mean.groupby("fold"):
    start_date = df_fold["date"].min()
    end_date = df_fold["date"].max()
    fold_starts.append(start_date)
    plt.axvline(start_date, color="gray", linestyle="--", alpha=0.2)
    plt.axvline(end_date, color="gray", linestyle="--", alpha=0.3)

plt.xticks(fold_starts)

for fold, df_fold in df_mean.groupby("fold"):
    mid_date = df_fold["date"].iloc[len(df_fold) // 2]
    plt.text(mid_date, plt.ylim()[1] * 0.98, f"Fold {fold}", ha="center", fontsize=9, alpha=0.7)

plt.grid(axis="y", which="major", linestyle="--", alpha=0.4)
plt.title("All folds – Model Predictions vs Actual", fontsize=16, fontweight="bold", pad=10)
plt.xlabel("Date", fontsize=13)
plt.ylabel("Scaled Close Price", fontsize=13)
plt.legend(fontsize=11)
plt.tight_layout()
plt.show()

# Per-fold plots

for fold_id, df_fold_group in df_mean.groupby("fold"):
    plt.figure(figsize=(10, 5))

    df_actual = df_fold_group.groupby("date")["actual"].mean().reset_index()
    plt.plot(
        df_actual["date"],
        df_actual["actual"],
        label="Actual",
        color="black",
        linewidth=2,
        linestyle="--",
    )

    for model_name, df_model in df_fold_group.groupby("model"):
        df_model = df_model.sort_values("date")
        plt.plot(
            df_model["date"],
            df_model["predicted"],
            linewidth=2,
            label=f"{model_name} – Predicted",
        )

    for date in df_actual["date"]:
        plt.axvline(x=date, color="gray", linestyle=":", linewidth=0.8, alpha=0.3)

    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)
    plt.title(f"Fold {fold_id} – Model Predictions vs Actual", fontsize=16, fontweight="bold", pad=10)
    plt.xlabel("Date", fontsize=13)
    plt.ylabel("Scaled Close Price", fontsize=13)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()
