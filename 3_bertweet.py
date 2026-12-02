"""Approach 3: fine-tuned BERTweet

Owner: Anson Jiang

Run:  python 3_bertweet.py
"""
from argparse import ArgumentParser
from pathlib import Path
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
from src.evaluate import RESULTS_DIR, compute_metrics, save_results

MODEL_NAME = "vinai/bertweet-base"
MAX_LENGTH = 128
SEED = 42


def main():
    parser = ArgumentParser(description="Fine-tune BERTweet on TweetEval irony.")
    parser.add_argument("--cpu", action="store_true", help="Train on CPU instead of using a GPU.")
    options = parser.parse_args()

    set_seed(SEED)
    data = load_irony()
    train, val, test = data["train"], data["validation"], data["test"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False, normalization=True)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    def encode(frame):
        dataset = Dataset.from_pandas(frame, preserve_index=False)
        return dataset.map(tokenize, batched=True, remove_columns=["text"])

    def evaluate_predictions(prediction):
        labels = prediction.predictions.argmax(axis=-1)
        return {"macro_f1": compute_metrics(prediction.label_ids, labels)["macro_f1"]}

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_NAMES),
        id2label=LABEL_NAMES,
        label2id={name: label for label, name in LABEL_NAMES.items()},
    )

    with TemporaryDirectory(prefix="bertweet-checkpoints-") as checkpoint_dir:
        args = TrainingArguments(
            output_dir=checkpoint_dir,
            num_train_epochs=3,
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            seed=SEED,
            report_to="none",
            use_cpu=options.cpu,
            dataloader_pin_memory=not options.cpu,
        )
        print(f"Fine-tuning {MODEL_NAME} on {args.device}")
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=encode(train),
            eval_dataset=encode(val),
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=evaluate_predictions,
        )
        trainer.train()
        model_dir = Path(RESULTS_DIR) / "bertweet_model"
        trainer.save_model(str(model_dir))
        print(f"Saved best model to {model_dir}")
        preds = trainer.predict(encode(test.drop(columns="label"))).predictions.argmax(axis=-1)

    save_results(
        "bertweet", test["text"], test["label"], preds,
        extra={
            "approach": "fine-tuned BERTweet",
            "model": MODEL_NAME,
            "validation_macro_f1": trainer.state.best_metric,
            "epochs": args.num_train_epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.per_device_train_batch_size,
            "max_length": MAX_LENGTH,
            "weight_decay": args.weight_decay,
            "seed": SEED,
        },
    )


if __name__ == "__main__":
    main()
