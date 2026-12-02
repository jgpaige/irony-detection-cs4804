"""Approach 2: fine-tuned DistilBERT

Owner: Rushil Nagulapati

Run:  python 2_distilbert.py
"""
from tempfile import TemporaryDirectory

from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.data import LABEL_NAMES, load_irony
from src.evaluate import compute_metrics, save_results


MODEL_NAME = "distilbert/distilbert-base-uncased"
SEED = 42


def tokenize_split(frame, tokenizer, include_labels=True):
    columns = {"text": frame["text"].tolist()}
    if include_labels:
        columns["labels"] = frame["label"].tolist()

    return Dataset.from_dict(columns).map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=128),
        batched=True,
        remove_columns=["text"],
    )


def validation_metrics(evaluation):
    preds = evaluation.predictions.argmax(axis=-1)
    return {"macro_f1": compute_metrics(evaluation.label_ids, preds)["macro_f1"]}


def main():
    set_seed(SEED)
    data = load_irony()
    train, val, test = data["train"], data["validation"], data["test"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_NAMES),
        id2label=LABEL_NAMES,
        label2id={name: label for label, name in LABEL_NAMES.items()},
    )

    with TemporaryDirectory(prefix="distilbert-") as checkpoint_dir:
        args = TrainingArguments(
            output_dir=checkpoint_dir,
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            num_train_epochs=3,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            seed=SEED,
            report_to="none",
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tokenize_split(train, tokenizer),
            eval_dataset=tokenize_split(val, tokenizer),
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=validation_metrics,
        )
        trainer.train()

        test_dataset = tokenize_split(test, tokenizer, include_labels=False)
        preds = trainer.predict(test_dataset).predictions.argmax(axis=-1).tolist()

    run_name = "distilbert"
    save_results(run_name, test["text"], test["label"], preds)


if __name__ == "__main__":
    main()
