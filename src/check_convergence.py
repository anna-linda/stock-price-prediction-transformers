"""
Check Transformer convergence on sliding time folds.

Trains a StockTransformer on multiple folds,
averages train/validation losses per epoch,
and saves a convergence plot for a chosen dataset and feature set.
"""

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformer_utils import StockTransformer, build_fold_sequences, load_data, scale_per_ticker, generate_sliding_folds
from transformer_train_evaluate import train_one_fold

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

def check_convergence(input_file, feature_cols, title, output_plot, num_folds=3, num_epochs=30,
    seq_len=40, horizon=1, d_model=64, nhead=2, num_layers=2, lr=1e-4, batch_size=128,
):

    df, ticker2id = load_data(input_file)
    folds = generate_sliding_folds("2020-01-01", df=df, num_folds=num_folds)

    all_epoch_losses = []

    for f in folds:
        print(f"\nUsing Fold {f['fold']}")

        # load data, build sequences
        train_df = df[(df["date"] >= f["train_start"]) & (df["date"] <= f["train_end"])]
        val_df = df[(df["date"] >= f["val_start"]) & (df["date"] <= f["val_end"])]
        train_df, val_df = scale_per_ticker(train_df, val_df, None)
        X_train, y_train, ticker_train, _ = build_fold_sequences(train_df, feature_cols, seq_len, horizon, ticker2id)
        X_val, y_val, ticker_val, _ = build_fold_sequences(val_df, feature_cols, seq_len, horizon, ticker2id)


        X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
        ticker_train = torch.tensor(ticker_train, dtype=torch.long).to(device)
        X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
        y_val = torch.tensor(y_val, dtype=torch.float32).to(device)
        ticker_val = torch.tensor(ticker_val, dtype=torch.long).to(device)

        model = StockTransformer(
            num_tickers=len(ticker2id),
            input_dim=X_train.shape[2],
            seq_len=seq_len,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            horizon=horizon,
        ).to(device)

        _, _, epoch_losses = train_one_fold(
            model,
            (X_train, ticker_train, y_train),
            (X_val, ticker_val, y_val),
            device,
            num_epochs=num_epochs,
            lr=lr,
            batch_size=batch_size,
        )

        all_epoch_losses.append(epoch_losses)

    # average losses across folds
    mean_train = np.mean([[x[0] for x in fold] for fold in all_epoch_losses], axis=0)
    mean_val = np.mean([[x[1] for x in fold] for fold in all_epoch_losses], axis=0)

    plt.figure(figsize=(7, 4))
    plt.plot(mean_train, label="Train MSE")
    plt.plot(mean_val, label="Validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xticks(ticks=range(len(mean_train)), labels=range(1, len(mean_train) + 1))
    plt.ylim(0, 0.4)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_plot)
    plt.show()



if __name__ == "__main__":
    # Choose convergence check settings
    # time-series only
    check_convergence(
        input_file="../datasets/all_stocks_features.csv",
        feature_cols=["close_scaled", "dow_sin", "dow_cos", "dom_sin", "dom_cos", "month_sin", "month_cos"],
        title="Transformer convergence - time series (3 folds)",
        output_plot="timeseries_convergence_plot.png",
    )

    # sentiment
    # check_convergence(
    #     input_file="../datasets/stocks_and_sentiment_data.csv",
    #     feature_cols=["close_scaled", "dow_sin", "dow_cos", "dom_sin", "dom_cos", "month_sin", "month_cos",
    #                  "sentiment", "sentiment_3d", "has_sentiment"],
    #     title="Transformer convergence - sentiment-enhanced data (3 folds)",
    #     output_plot="sentiment_convergence_plot.png",
    # )