"""
Core model and data utilities for the StockTransformer.

Defines:
- StockTransformer and PositionalEncoding modules
- helpers to load data, build sequences per fold, scale prices per ticker
- a sliding-fold generator for time-series cross-validation.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from sklearn.preprocessing import StandardScaler

class StockTransformer(nn.Module):
    """
    Transformer model for stock price prediction, based on time-series data.
    """
    def __init__(self, num_tickers, input_dim, seq_len, d_model=64, nhead=4, num_layers=2, horizon=5):
        super().__init__()
        self.ticker_embedding = nn.Embedding(num_tickers, 50)
        self.linear_in = nn.Linear(input_dim + 50, d_model)
        self.pos_encoder = PositionalEncoding(d_model)  # positional embedding
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, horizon)

    def forward(self, x, ticker_idx):
        ticker_emb = self.ticker_embedding(ticker_idx)
        ticker_emb = ticker_emb.unsqueeze(1).repeat(1, x.size(1), 1)
        x = torch.cat([x, ticker_emb], dim=-1)
        x = self.linear_in(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x[:, -1, :]  
        return self.fc_out(x)

class PositionalEncoding(nn.Module):
    """
    Positional encoding module to add positional information to input embeddings.
    """
    def __init__(self, d_model, max_len=1100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # add positional encoding to input embeddings
        x = x + self.pe[:, :x.size(1)]
        return x

def load_data(file_path):
    """
    Load stock data from CSV and create a ticker→ID mapping.
    """
    df = pd.read_csv(file_path)
    tickers = df['stock'].unique()
    ticker2id = {t: i for i, t in enumerate(tickers)}
    return df, ticker2id

def make_sequences(X, y, seq_len=60, horizon=5):
    """
    Create input-output sequences for the model.
    """
    Xs, ys = [], []
    for i in range(len(X) - seq_len - horizon):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len:i+seq_len+horizon])
    return np.array(Xs), np.array(ys)

def build_fold_sequences(df_subset, feature_cols, seq_len, horizon, ticker2id):
    """ 
    Build sequences for all tickers in the given DataFrame subset.
    Includes target dates corresponding to each prediction target.
    """
    X_all, y_all, ticker_ids, target_dates = [], [], [], []

    for ticker, group in df_subset.groupby('stock'):
        group = group.sort_values('date').reset_index(drop=True)
        X = group[feature_cols].values
        y = group['close_scaled'].values
        dates = group['date'].values

        X_seq, y_seq = make_sequences(X, y, seq_len, horizon)
        target_dates_seq = dates[-len(y_seq):]

        X_all.append(X_seq)
        y_all.append(y_seq)
        ticker_ids.append(np.full(len(X_seq), ticker2id[ticker]))
        target_dates.append(target_dates_seq)

    return (np.concatenate(X_all), np.concatenate(y_all), np.concatenate(ticker_ids), np.concatenate(target_dates))

def scale_per_ticker(train_df, val_df, test_df=None):
    """
    Scale 'close' prices per ticker using StandardScaler.
    """
    for ticker in train_df['stock'].unique():
        scaler = StandardScaler()
        mask_train = train_df['stock'] == ticker
        mask_val = val_df['stock'] == ticker
        
        scaler.fit(train_df.loc[mask_train, ['close']])
        train_df.loc[mask_train, 'close_scaled'] = scaler.transform(train_df.loc[mask_train, ['close']])
        val_df.loc[mask_val, 'close_scaled'] = scaler.transform(val_df.loc[mask_val, ['close']])
        
        if test_df is not None:
            mask_test = test_df['stock'] == ticker
            test_df.loc[mask_test, 'close_scaled'] = scaler.transform(test_df.loc[mask_test, ['close']])
    
    return (train_df, val_df, test_df) if test_df is not None else (train_df, val_df)

def generate_sliding_folds(start_date, num_folds=15, df=None):
    """ 
    Generate sliding time-series folds for cross-validation.
    """
    folds = []
    start = pd.to_datetime(start_date)

    # convert to datetime and set maximum date as cutoff
    if df is not None:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        max_date = df["date"].max()
    else:
        max_date = pd.Timestamp("2023-12-31")

    # create folds
    for i in range(num_folds):
        train_start = start + relativedelta(months=4*i) # shift every fold by 4 months
        train_end   = train_start + relativedelta(months=14) - pd.Timedelta(days=1)
        val_start   = train_end + pd.Timedelta(days=1)
        val_end     = val_start + relativedelta(months=3) - pd.Timedelta(days=1)
        test_start  = val_end + pd.Timedelta(days=1)
        test_end    = test_start + relativedelta(months=3) - pd.Timedelta(days=1)

        # stop creating new folds if test end exceeds max date
        if test_end > max_date:
            if test_start < max_date:
                test_end = max_date - pd.Timedelta(days=1)
            else:
                break

        folds.append({
            'fold': i + 1,
            'train_start': train_start.strftime('%Y-%m-%d'),
            'train_end': train_end.strftime('%Y-%m-%d'),
            'val_start': val_start.strftime('%Y-%m-%d'),
            'val_end': val_end.strftime('%Y-%m-%d'),
            'test_start': test_start.strftime('%Y-%m-%d'),
            'test_end': test_end.strftime('%Y-%m-%d')
        })

    return folds