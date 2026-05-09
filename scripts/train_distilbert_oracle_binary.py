import os
import json
import math
import inspect
import argparse
import numpy as np

from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


LABEL2ID = {
    "SUPPORTS": 0,
    "REFUTES": 1,
}

ID2LABEL = {
    0: "SUPPORTS",
    1: "REFUTES",
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_name",
        type=str,
        default="distilbert-base-uncased",
        help="HF model name"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=256,
        help="Maximum token length"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=16,
        help="Per-device train batch size"
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=32,
        help="Per-device eval/test batch size"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="Weight decay"
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=100,
        help="Logging interval"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    return parser.parse_args()


def get_project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="macro",
        zero_division=0,
    )

    per_p, per_r, per_f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )

    cm = confusion_matrix(labels, preds, labels=[0, 1])

    metrics = {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,

        "supports_precision": per_p[0],
        "supports_recall": per_r[0],
        "supports_f1": per_f1[0],

        "refutes_precision": per_p[1],
        "refutes_recall": per_r[1],
        "refutes_f1": per_f1[1],

        # confusion matrix with label order [SUPPORTS=0, REFUTES=1]
        "supports_as_supports": int(cm[0, 0]),
        "supports_as_refutes": int(cm[0, 1]),
        "refutes_as_supports": int(cm[1, 0]),
        "refutes_as_refutes": int(cm[1, 1]),
    }
    return metrics


def build_training_args(args, output_dir: str):
    kwargs = dict(
        output_dir=output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        remove_unused_columns=True,
        seed=args.seed,
        data_seed=args.seed,
    )

    sig = inspect.signature(TrainingArguments.__init__).parameters

    if "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = "epoch"
    elif "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"

    if "save_strategy" in sig:
        kwargs["save_strategy"] = "epoch"

    if "logging_strategy" in sig:
        kwargs["logging_strategy"] = "steps"

    if "fp16" in sig:
        import torch
        kwargs["fp16"] = torch.cuda.is_available()

    return TrainingArguments(**kwargs)


def save_json(path: str, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_test_predictions(path: str, raw_test_dataset, logits: np.ndarray):
    probs = softmax_np(logits)
    preds = np.argmax(logits, axis=-1)

    with open(path, "w", encoding="utf-8") as f:
        for i in range(len(raw_test_dataset)):
            ex = raw_test_dataset[i]

            row = {
                "id": ex["id"],
                "claim": ex["claim"],
                "evidence_text": ex["evidence_text"],
                "gold_label": ex["label"],
                "gold_label_id": int(ex["label_id"]),
                "pred_label": ID2LABEL[int(preds[i])],
                "pred_label_id": int(preds[i]),
                "prob_supports": float(probs[i][0]),
                "prob_refutes": float(probs[i][1]),
                "annotation_id": ex.get("annotation_id", None),
                "evidence_set_index": ex.get("evidence_set_index", None),
                "evidence_pages": ex.get("evidence_pages", []),
                "evidence_sentence_ids": ex.get("evidence_sentence_ids", []),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    set_seed(args.seed)

    project_root = get_project_root()

    data_dir = os.path.join(project_root, "data", "fever", "processed", "oracle_binary")
    train_file = os.path.join(data_dir, "train.jsonl")
    val_file = os.path.join(data_dir, "val.jsonl")
    test_file = os.path.join(data_dir, "test.jsonl")

    output_dir = os.path.join(project_root, "outputs", "distilbert_oracle_binary")
    ensure_dir(output_dir)

    for p in [train_file, val_file, test_file]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺少文件: {p}")

    print("project_root =", project_root)
    print("data_dir     =", data_dir)
    print("output_dir   =", output_dir)

    data_files = {
        "train": train_file,
        "validation": val_file,
        "test": test_file,
    }

    raw_datasets = load_dataset("json", data_files=data_files)

    print("\nLoaded dataset sizes:")
    print("train      =", len(raw_datasets["train"]))
    print("validation =", len(raw_datasets["validation"]))
    print("test       =", len(raw_datasets["test"]))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def preprocess_function(examples):
        tokenized = tokenizer(
            examples["claim"],
            examples["evidence_text"],
            truncation=True,
            max_length=args.max_length,
        )
        tokenized["labels"] = examples["label_id"]
        return tokenized

    tokenized_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        desc="Tokenizing claim + evidence_text",
    )
    # 只保留模型训练真正需要的列，避免原始字符串列（如 label / claim / evidence_text）进入 collator
    keep_columns = ["input_ids", "attention_mask", "labels"]
    if "token_type_ids" in tokenized_datasets["train"].column_names:
        keep_columns.append("token_type_ids")

    remove_columns = [
        c for c in tokenized_datasets["train"].column_names
        if c not in keep_columns
    ]

    tokenized_datasets = tokenized_datasets.remove_columns(remove_columns)

    print("\nColumns after cleanup:")
    print(tokenized_datasets["train"].column_names)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = build_training_args(args, output_dir)
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer_sig = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    print("\n===== START TRAINING =====")
    train_result = trainer.train()

    print("\n===== SAVE BEST MODEL =====")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    train_metrics = train_result.metrics
    trainer.log_metrics("train", train_metrics)
    trainer.save_metrics("train", train_metrics)
    trainer.save_state()

    print("\n===== VALIDATION EVALUATION =====")
    val_metrics = trainer.evaluate(eval_dataset=tokenized_datasets["validation"])
    trainer.log_metrics("validation", val_metrics)
    trainer.save_metrics("validation", val_metrics)

    print("\n===== TEST EVALUATION =====")
    test_output = trainer.predict(tokenized_datasets["test"])
    test_metrics = test_output.metrics
    trainer.log_metrics("test", test_metrics)
    trainer.save_metrics("test", test_metrics)

    test_pred_path = os.path.join(output_dir, "test_predictions.jsonl")
    save_test_predictions(
        path=test_pred_path,
        raw_test_dataset=raw_datasets["test"],
        logits=test_output.predictions,
    )

    run_config = {
        "model_name": args.model_name,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "train_file": train_file,
        "val_file": val_file,
        "test_file": test_file,
        "output_dir": output_dir,
    }
    save_json(os.path.join(output_dir, "run_config.json"), run_config)

    print("\nDone.")
    print("Saved artifacts:")
    print(os.path.join(output_dir, "config.json"))
    print(os.path.join(output_dir, "model.safetensors"))
    print(os.path.join(output_dir, "tokenizer_config.json"))
    print(os.path.join(output_dir, "test_results.json"))
    print(os.path.join(output_dir, "test_predictions.jsonl"))


if __name__ == "__main__":
    main()