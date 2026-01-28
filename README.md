# Short-term stock price prediction with Transformers and financial news sentiment

Stock price prediction project using a Transformer encoder on historical prices and sentiment features from FinBERT‑classified financial news headlines.

## Authors

This project was originally developed as a two-person course project.
This repository contains my personal, cleaned-up version of the code.

## Overview

This project investigates whether short‑term stock returns can be better predicted by combining:
- Time‑series features of daily stock prices (including cyclical date features)
- News sentiment from a fine‑tuned FinBERT model
- A shared StockTransformer model across multiple tickers

The work focuses on:
- Building clean, reusable data pipelines for price and news data
- Fine‑tuning FinBERT on labeled financial sentiment data
- Training and evaluating Transformer models with and without sentiment
- Visualizing model performance across rolling time‑series folds

> Note: The goal is **not** to beat the market, but to explore how Transformer‑based models behave on noisy financial time series and how sentiment features affect performance.

## Repository structure

.
├── src/
│   ├── data_pipeline.py                 # Build all datasets (prices, features, sentiment merge)
│   ├── finetune_finBERT.py             # Fine-tune FinBERT on labeled financial sentiment data
│   ├── finBERT_classify_news.py        # Use fine-tuned FinBERT to classify news headlines
│   ├── transformer_utils.py            # StockTransformer model and core data helpers
│   ├── transformer_train_evaluate.py   # Training and rolling evaluation across folds
│   ├── run_transformer.py              # Run baseline vs sentiment-enhanced Transformer experiments
│   ├── transformer_hyperparam_tuning.py# Hyperparameter tuning for the Transformer with Ray Tune
│   ├── check_convergence.py            # Sanity check: training vs validation loss over epochs
│   └── visualize.py                    # Plots for stock prices and model predictions
├── requirements.txt
└── README.md

## Data sources

This repository does **not** include any data files.

The experiments use:
- Daily stock prices from Yahoo Finance: https://finance.yahoo.com
- FNSPID dataset (financial news + prices): https://arxiv.org/abs/2402.06698
- SEntFiN dataset (labeled financial sentiment): https://asistdl.onlinelibrary.wiley.com/doi/10.1002/asi.24634

The FinBERT model for financial sentiment analysis: https://arxiv.org/abs/1908.10063

