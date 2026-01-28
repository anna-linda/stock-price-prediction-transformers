"""
Fine-tune the FinBERT model on labeled financial sentiment data.

Loads the finetune dataset, tokenizes text, fine-tunes FinBERT,
evaluates before/after, and saves the fine-tuned model.
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
import pandas as pd
from datasets import Dataset

def load_model_and_tokenizer(model_name = "ProsusAI/finbert"):
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("FinBERT loaded successfully")
    print("Label mapping:", model.config.label2id)
    return model, tokenizer

def load_and_split_dataset(path = "../datasets/finBERT_finetune_dataset.csv", seed = 104):
    df = pd.read_csv(path)
    dataset = Dataset.from_pandas(df)

    # train/test split
    dataset = dataset.train_test_split(test_size=0.2, seed=seed)

    # split train into train/validation
    train_valid = dataset["train"].train_test_split(test_size=0.1, seed=seed)
    dataset["train"] = train_valid["train"]
    dataset["validation"] = train_valid["test"]

    return dataset


def tokenize_dataset(dataset, tokenizer):
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding=True, max_length=128)

    return dataset.map(tokenize, batched=True)


def build_trainer(model, tokenizer, tokenized, output_dir = "../models/finbert_finetuned", learning_rate = 3e-5, batch_size = 16, num_epochs = 2, weight_decay = 0.05):
    accuracy = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds = preds.argmax(-1)
        return accuracy.compute(predictions=preds, references=labels)

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="no",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        num_train_epochs=num_epochs,
        weight_decay=weight_decay,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    return trainer

if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    dataset = load_and_split_dataset()
    tokenized = tokenize_dataset(dataset, tokenizer)

    trainer = build_trainer(model, tokenizer, tokenized)

    # evaluate base FinBERT before fine-tuning
    baseline_results = trainer.evaluate(tokenized["test"])
    print(f"Baseline accuracy before fine-tuning: {baseline_results['eval_accuracy']:.4f}")

    # fine-tune FinBERT
    trainer.train()

    # evaluate after fine-tuning
    finetuned_results = trainer.evaluate(tokenized["test"])
    print(f"Accuracy after fine-tuning: {finetuned_results['eval_accuracy']:.4f}")

    # save model and tokenizer
    output_dir = "../models/finbert_finetuned"
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Fine-tuned FinBERT model saved to {output_dir}")