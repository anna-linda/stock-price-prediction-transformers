"""
Classify financial news headlines with a fine-tuned FinBERT model.

Loads a fine-tuned FinBERT, predicts sentiment for unlabeled headlines,
and saves the classified dataset with sentiment labels.
"""

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# load fine-tuned FinBERT model
model_path = "../models/finbert_finetuned"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

unlabeled_news = pd.read_csv("../datasets/financial_news_data_2020_2023.csv")
texts = unlabeled_news["Article_title"].astype(str).tolist()
print(f"Number of headlines to classify: {len(texts)}")

batch_size = 16
predictions = []

with torch.no_grad():
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=128).to(device)

        # mixed precision inference for faster GPU execution
        with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=-1)
            predictions.extend(preds.cpu().numpy())

# map numeric predictions to numeric class labels (0=positive, 1=negative, 2=neutral)
unlabeled_news["Predicted_sentiment"] = predictions

output_path = "../datasets/financial_news_data_2020_2023_classified.csv"
unlabeled_news.to_csv(output_path, index=False)
print(f"Classified {len(unlabeled_news)} headlines. Saved to {output_path}")
