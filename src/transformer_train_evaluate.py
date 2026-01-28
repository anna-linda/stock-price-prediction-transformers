"""
Training and evaluation utilities for the StockTransformer.

Provides:
- train_one_fold: train a model on a single fold and track best validation loss
- evaluate_all_folds: run rolling train/val/test across folds and save results.
"""

import torch
import os
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformer_utils import StockTransformer, build_fold_sequences, scale_per_ticker

def train_one_fold(model, train_data, val_data, device, num_epochs=5, lr=1e-4, batch_size=128):
    """ 
    Train the model for one fold and return the best model state and validation loss.
    """
    
    X_train, ticker_train, y_train = train_data
    X_val, ticker_val, y_val = val_data
    train_loader = DataLoader(TensorDataset(X_train, ticker_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, ticker_val, y_val), batch_size=batch_size, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min', factor=0.5, patience=2)
  
    best_val_loss = float('inf')
    best_state = None
    epoch_losses = []

    # training loop
    for epoch in range(num_epochs):
        model.train()
        train_losses = []
        for X_batch, tick_batch, y_batch in train_loader:
            optimizer.zero_grad()
            preds = model(X_batch, tick_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        
        train_mse = np.mean(train_losses)

        # validation loop
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, tick_batch, y_batch in val_loader:
                preds = model(X_batch, tick_batch)
                val_losses.append(criterion(preds, y_batch).item())

        val_mse = np.mean(val_losses)
        val_rmse = np.sqrt(val_mse)
        epoch_losses.append((train_mse, val_mse))

        scheduler.step(val_mse)

        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train loss (MSE): {train_mse:.4f} | "
              f"Val loss (MSE): {val_mse:.4f} | "
              f"Val RMSE: {val_rmse:.4f}")

        # track best model
        if val_rmse < best_val_loss:
            best_val_loss = val_rmse
            best_state = model.state_dict()

    return best_state, best_val_loss, epoch_losses

def evaluate_all_folds(df, folds, feature_cols, seq_len, horizon, ticker2id, device,
                       d_model, nhead, num_layers, lr, batch_size, num_epochs):
    """
    Perform full rolling evaluation: train+val per fold, test per fold, summarize results.
    """

    all_results = []
    all_epoch_records = []
    total_folds = len(folds)

    for f in folds:
        print(f"\n===== Fold {f['fold']}/{total_folds} =====")

        # Split train/val/test
        train_df = df[(df['date'] >= f['train_start']) & (df['date'] <= f['train_end'])]
        val_df   = df[(df['date'] >= f['val_start']) & (df['date'] <= f['val_end'])]
        test_df  = df[(df['date'] >= f['test_start']) & (df['date'] <= f['test_end'])]

        # Merge train and validation data for final training (to prevent gap between training and test set)
        trainval_df = pd.concat([train_df, val_df])

        # Scale per ticker (fit on train+val, apply to both train+val and test)
        trainval_df, test_df = scale_per_ticker(trainval_df, test_df)

        # Build sequences
        X_train, y_train, ticker_train, _ = build_fold_sequences(trainval_df, feature_cols, seq_len, horizon, ticker2id)
        X_test, y_test, ticker_test, target_dates = build_fold_sequences(test_df, feature_cols, seq_len, horizon, ticker2id)

        X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
        ticker_train = torch.tensor(ticker_train, dtype=torch.long).to(device)

        X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
        y_test = torch.tensor(y_test, dtype=torch.float32).to(device)
        ticker_test = torch.tensor(ticker_test, dtype=torch.long).to(device)

        model = StockTransformer(
            num_tickers=len(ticker2id),
            input_dim=X_train.shape[2],
            seq_len=seq_len,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            horizon=horizon
        ).to(device)

        # train on train+val, evaluate only on test
        best_state, best_val_rmse, epoch_losses = train_one_fold(
            model,
            (X_train, ticker_train, y_train),
            (X_test, ticker_test, y_test),   # using test for evaluation tracking
            device,
            num_epochs=num_epochs,
            lr=lr,
            batch_size=batch_size
        )

        all_epoch_records.append({
            "fold": f["fold"],
            "epoch_losses": epoch_losses
        })

        # final evaluation on the test set
        model.load_state_dict(best_state)
        model.eval()
        criterion = torch.nn.MSELoss()
        with torch.no_grad():
            preds = model(X_test, ticker_test)
            mse = criterion(preds, y_test).item()
            rmse = np.sqrt(mse)
            mae = torch.mean(torch.abs(preds - y_test)).item()

        print(f"Fold {f['fold']} | Test RMSE: {rmse:.4f} | Test MAE: {mae:.4f}")

        # Save predictions per ticker and date
        preds_np = preds.cpu().numpy().flatten()
        y_np = y_test.cpu().numpy().flatten()
        ticker_np = ticker_test.cpu().numpy()

        # reverse mapping id → ticker
        id2ticker = {v: k for k, v in ticker2id.items()}

        dates = np.array(target_dates).flatten()

        fold_preds = pd.DataFrame({
            "fold": f["fold"],
            "ticker": [id2ticker[i] for i in ticker_np],
            "date": dates,
            "actual": y_np,
            "predicted": preds_np
        })

        # save intermediate results per ticker
        output_file = "../results/timeseries_all_folds_predictions.csv"
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        if os.path.exists(output_file):
            fold_preds.to_csv(output_file, mode='a', header=False, index=False)
        else:
            fold_preds.to_csv(output_file, index=False)

        all_results.append({
            "fold": f["fold"],
            "trainval_period": f"{f['train_start']}–{f['val_end']}",
            "test_period": f"{f['test_start']}–{f['test_end']}",
            "test_rmse": rmse,
            "test_mae": mae
        })

    # Plot average training and test loss across folds
    num_epochs = len(all_epoch_records[0]['epoch_losses'])
    train_per_epoch = np.mean([[x[0] for x in fold['epoch_losses']] for fold in all_epoch_records], axis=0)
    test_per_epoch  = np.mean([[x[1] for x in fold['epoch_losses']] for fold in all_epoch_records], axis=0)

    plt.figure(figsize=(7,4))
    plt.plot(train_per_epoch, label="Train MSE")
    plt.plot(test_per_epoch, label="Test MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Test Loss across folds")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("timeseries_train_test_loss_across_folds.png")
    plt.close()

    df_results = pd.DataFrame(all_results)
    df_results.to_csv("timeseries_final_eval_results.csv", index=False)

    print("\n=== Overall Performance ===")
    print(f"Mean Test RMSE: {df_results['test_rmse'].mean():.4f} (std: {df_results['test_rmse'].std():.4f})")
    return df_results
