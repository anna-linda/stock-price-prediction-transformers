"""
Hyperparameter tuning for the StockTransformer using Ray Tune.

Runs a search over Transformer architecture and training hyperparameters
on the most recent sliding fold, and reports the best configuration.
"""

import torch
import ray
from ray import tune
from ray.air import RunConfig
from ray.tune.schedulers import ASHAScheduler
from transformer_utils import StockTransformer, build_fold_sequences, load_data, scale_per_ticker, generate_sliding_folds
from transformer_train_evaluate import train_one_fold
import numpy as np

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

def prepare_data():
    input_file = "../datasets/all_stocks_features.csv"
    feature_cols = [
        "close_scaled", "dow_sin", "dow_cos",
        "dom_sin", "dom_cos", "month_sin", "month_cos",
    ]
    seq_len, horizon = 40, 1

    df, ticker2id = load_data(input_file)
    folds = generate_sliding_folds("2020-01-01", df=df)

    # use most recent fold for tuning
    selected_folds = [folds[-1]]

    return df, ticker2id, feature_cols, seq_len, horizon, selected_folds

def train_tune(config, df_id, ticker2id_id, feature_cols, seq_len, horizon, selected_folds):
    """
    Train StockTransformer with given hyperparams on selected folds and report mean validation loss.
    """
    df = ray.get(df_id)
    ticker2id = ray.get(ticker2id_id)

    val_losses = []

    for fold in selected_folds:
        # split train/val
        train_df = df[(df["date"] >= fold["train_start"]) & (df["date"] <= fold["train_end"])]
        val_df = df[(df["date"] >= fold["val_start"]) & (df["date"] <= fold["val_end"])]

        # scale per ticker
        train_df, val_df = scale_per_ticker(train_df, val_df)

        # build sequences
        X_train, y_train, ticker_train, _ = build_fold_sequences(train_df, feature_cols, seq_len, horizon, ticker2id)
        X_val, y_val, ticker_val, _ = build_fold_sequences(val_df, feature_cols, seq_len, horizon, ticker2id)

        X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
        ticker_train = torch.tensor(ticker_train, dtype=torch.long).to(device)

        X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
        y_val = torch.tensor(y_val, dtype=torch.float32).to(device)
        ticker_val = torch.tensor(ticker_val, dtype=torch.long).to(device)

        train_data = (X_train, ticker_train, y_train)
        val_data = (X_val, ticker_val, y_val)

        model = StockTransformer(
            num_tickers=len(ticker2id),
            input_dim=X_train.shape[2],
            seq_len=seq_len,
            d_model=config["d_model"],
            nhead=config["nhead"],
            num_layers=config["num_layers"],
            horizon=horizon,
        ).to(device)

        _, best_val_loss, _ = train_one_fold(
            model,
            train_data,
            val_data,
            device,
            num_epochs=config["num_epochs"],
            lr=config["lr"],
            batch_size=config["batch_size"],
        )
        val_losses.append(best_val_loss)

    tune.report(val_loss=float(np.mean(val_losses)))

if __name__ == "__main__":
    df, ticker2id, feature_cols, seq_len, horizon, selected_folds = prepare_data()

    # put large objects into Ray's object store
    df_id = ray.put(df)
    ticker2id_id = ray.put(ticker2id)

    # hyperparameters to try
    search_space = {
        "d_model": tune.choice([64, 128]),
        "nhead": tune.choice([2, 4, 8]),
        "num_layers": tune.choice([2, 3]),
        "lr": tune.choice([1e-4, 5e-4, 1e-3]),
        "batch_size": tune.choice([64, 128]),
        "num_epochs": 5,
    }

    scheduler = ASHAScheduler(
        metric="val_loss",
        mode="min",
        grace_period=1,
        reduction_factor=2,
    )

    train_tune_wrapped = tune.with_parameters(
        train_tune,
        df_id=df_id,
        ticker2id_id=ticker2id_id,
        feature_cols=feature_cols,
        seq_len=seq_len,
        horizon=horizon,
        selected_folds=selected_folds,
    )

    train_tune_with_resources = tune.with_resources(train_tune_wrapped, {"cpu": 2, "gpu": 1})

    tuner = tune.Tuner(
        train_tune_with_resources,
        param_space=search_space,
        tune_config=tune.TuneConfig(
            scheduler=scheduler,
            num_samples=20, # number of hyperparam combinations to try
        ),
        run_config=RunConfig(),
    )

    results = tuner.fit()
    best_result = results.get_best_result(metric="val_loss", mode="min")

    print("\nBest hyperparameters found:", best_result.config)
    print("Best mean val_loss:", best_result.metrics["val_loss"])

