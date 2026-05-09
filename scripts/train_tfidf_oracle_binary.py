import os
import json
import argparse
from typing import List, Dict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import Pipeline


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
        "--ngram_max",
        type=int,
        default=2,
        help="max ngram for TF-IDF"
    )
    parser.add_argument(
        "--min_df",
        type=int,
        default=2,
        help="min_df for TF-IDF"
    )
    parser.add_argument(
        "--max_features",
        type=int,
        default=50000,
        help="max_features for TF-IDF"
    )
    parser.add_argument(
        "--C",
        type=float,
        default=4.0,
        help="inverse regularization strength for LogisticRegression"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed"
    )

    return parser.parse_args()


def get_project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_text(ex: Dict) -> str:
    claim = ex["claim"].strip()
    evidence = ex["evidence_text"].strip()
    return f"[CLAIM] {claim} [EVIDENCE] {evidence}"


def load_split(path: str):
    rows = read_jsonl(path)
    texts = [build_text(x) for x in rows]
    labels = [int(x["label_id"]) for x in rows]
    return rows, texts, labels


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    per_p, per_r, per_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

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

        "supports_as_supports": int(cm[0, 0]),
        "supports_as_refutes": int(cm[0, 1]),
        "refutes_as_supports": int(cm[1, 0]),
        "refutes_as_refutes": int(cm[1, 1]),
    }
    return metrics


def save_json(path: str, obj: Dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_predictions(path: str, raw_rows: List[Dict], probs: np.ndarray, preds: np.ndarray):
    with open(path, "w", encoding="utf-8") as f:
        for ex, prob, pred in zip(raw_rows, probs, preds):
            row = {
                "id": ex["id"],
                "claim": ex["claim"],
                "evidence_text": ex["evidence_text"],
                "gold_label": ex["label"],
                "gold_label_id": int(ex["label_id"]),
                "pred_label": ID2LABEL[int(pred)],
                "pred_label_id": int(pred),
                "prob_supports": float(prob[0]),
                "prob_refutes": float(prob[1]),
                "annotation_id": ex.get("annotation_id", None),
                "evidence_set_index": ex.get("evidence_set_index", None),
                "evidence_pages": ex.get("evidence_pages", []),
                "evidence_sentence_ids": ex.get("evidence_sentence_ids", []),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_metrics(name: str, metrics: Dict):
    print(f"\n===== {name} metrics =====")
    for k, v in metrics.items():
        print(f"{k:24s} = {v}")


def main():
    args = parse_args()

    project_root = get_project_root()
    data_dir = os.path.join(project_root, "data", "fever", "processed", "oracle_binary")
    out_dir = os.path.join(project_root, "outputs", "tfidf_oracle_binary")
    ensure_dir(out_dir)

    train_file = os.path.join(data_dir, "train.jsonl")
    val_file = os.path.join(data_dir, "val.jsonl")
    test_file = os.path.join(data_dir, "test.jsonl")

    for p in [train_file, val_file, test_file]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺少文件: {p}")

    print("project_root =", project_root)
    print("data_dir     =", data_dir)
    print("out_dir      =", out_dir)

    train_rows, train_texts, y_train = load_split(train_file)
    val_rows, val_texts, y_val = load_split(val_file)
    test_rows, test_texts, y_test = load_split(test_file)

    print("\nLoaded dataset sizes:")
    print("train =", len(train_rows))
    print("val   =", len(val_rows))
    print("test  =", len(test_rows))

    clf = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, args.ngram_max),
                min_df=args.min_df,
                max_features=args.max_features,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=args.C,
                max_iter=2000,
                solver="liblinear",
                random_state=args.seed,
            ),
        ),
    ])

    print("\n===== START TRAINING TF-IDF + LOGREG =====")
    clf.fit(train_texts, y_train)

    # validation
    val_preds = clf.predict(val_texts)
    val_probs = clf.predict_proba(val_texts)
    val_metrics = compute_metrics(y_val, val_preds)

    # test
    test_preds = clf.predict(test_texts)
    test_probs = clf.predict_proba(test_texts)
    test_metrics = compute_metrics(y_test, test_preds)

    print_metrics("validation", val_metrics)
    print_metrics("test", test_metrics)

    # 保存 metrics
    save_json(os.path.join(out_dir, "validation_results.json"), val_metrics)
    save_json(os.path.join(out_dir, "test_results.json"), test_metrics)

    # 保存 config
    run_config = {
        "model_type": "tfidf_logreg",
        "input_format": "[CLAIM] claim [EVIDENCE] evidence_text",
        "ngram_max": args.ngram_max,
        "min_df": args.min_df,
        "max_features": args.max_features,
        "C": args.C,
        "seed": args.seed,
        "train_file": train_file,
        "val_file": val_file,
        "test_file": test_file,
        "out_dir": out_dir,
    }
    save_json(os.path.join(out_dir, "run_config.json"), run_config)

    # 保存测试集预测
    save_predictions(
        os.path.join(out_dir, "test_predictions.jsonl"),
        test_rows,
        test_probs,
        test_preds,
    )

    # 保存最重要的分类报告
    report = classification_report(
        y_test,
        test_preds,
        target_names=["SUPPORTS", "REFUTES"],
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    save_json(os.path.join(out_dir, "classification_report_test.json"), report)

    print("\nDone.")
    print("Saved artifacts:")
    print(os.path.join(out_dir, "validation_results.json"))
    print(os.path.join(out_dir, "test_results.json"))
    print(os.path.join(out_dir, "test_predictions.jsonl"))
    print(os.path.join(out_dir, "classification_report_test.json"))


if __name__ == "__main__":
    main()