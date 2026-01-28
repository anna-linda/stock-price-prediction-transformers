"""
Run StockTransformer experiments for time-series or sentiment-enhanced data.

Evaluates all sliding folds and saves a CSV with per-fold metrics
for the chosen configuration.
"""

import torch
from transformer_train_evaluate import evaluate_all_folds
from transformer_utils import load_data, generate_sliding_folds

device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")
print(f"Using device: {device}")

def run_experiment(mode):
    
    if mode not in {"timeseries", "sentiment"}:
        raise ValueError("mode must be 'timeseries' or 'sentiment'")
    
    if mode == "timeseries":
        input_file = "../datasets/all_stocks_features.csv"
        feature_cols = [
            "close_scaled", "dow_sin", "dow_cos",
            "dom_sin", "dom_cos", "month_sin", "month_cos",
        ]
        output_file = "final_evaluation_results_timeseries.csv"

    else:  # sentiment
        input_file = "../datasets/stocks_and_sentiment_data.csv"
        feature_cols = [
            "close_scaled", "dow_sin", "dow_cos",
            "dom_sin", "dom_cos", "month_sin", "month_cos",
            "sentiment", "sentiment_3d", "has_sentiment",
        ]
        output_file = "final_evaluation_results_sentiment.csv"

    seq_len, horizon = 40, 1

    # Hyperparameters
    d_model = 64
    nhead = 2
    num_layers = 2
    lr = 1e-4
    batch_size = 128
    num_epochs = 12

    df, ticker2id = load_data(input_file)
    folds = generate_sliding_folds("2020-01-01", df=df)

    # Evaluate all folds
    results_df = evaluate_all_folds(
        df=df,
        folds=folds,
        feature_cols=feature_cols,
        seq_len=seq_len,
        horizon=horizon,
        ticker2id=ticker2id,
        device=device,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        lr=lr,
        batch_size=batch_size,
        num_epochs=num_epochs,
    )

    results_df.to_csv(output_file, index=False)
    print(f"\nSaved evaluation results to {output_file}")


if __name__ == "__main__":
    # Choose experiment mode "timeseries" or "sentiment"
    run_experiment(mode="timeseries")
    # run_experiment(mode="sentiment")
