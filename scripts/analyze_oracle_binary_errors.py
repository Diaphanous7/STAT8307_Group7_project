import os
import json
import argparse
from collections import Counter, defaultdict
from statistics import mean

from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred_path",
        type=str,
        default=None,
        help="Path to test_predictions.jsonl. Default: outputs/distilbert_oracle_binary/test_predictions.jsonl"
    )
    parser.add_argument(
        "--run_config_path",
        type=str,
        default=None,
        help="Path to run_config.json. Default: outputs/distilbert_oracle_binary/run_config.json"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save analysis results. Default: outputs/distilbert_oracle_binary/error_analysis"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="How many examples to save for top error lists."
    )
    return parser.parse_args()


def get_project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: str, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_mean(xs):
    return float(mean(xs)) if xs else 0.0


def get_pred_confidence(ex: dict) -> float:
    if ex["pred_label"] == "SUPPORTS":
        return float(ex["prob_supports"])
    return float(ex["prob_refutes"])


def build_error_record(ex: dict, tokenizer, max_length: int):
    claim = ex["claim"]
    evidence_text = ex["evidence_text"]

    pair_enc = tokenizer(
        claim,
        evidence_text,
        truncation=False,
        add_special_tokens=True,
    )

    total_tokens = len(pair_enc["input_ids"])
    truncated = total_tokens > max_length

    record = {
        "id": ex["id"],
        "claim": claim,
        "evidence_text": evidence_text,
        "gold_label": ex["gold_label"],
        "pred_label": ex["pred_label"],
        "gold_label_id": int(ex["gold_label_id"]),
        "pred_label_id": int(ex["pred_label_id"]),
        "prob_supports": float(ex["prob_supports"]),
        "prob_refutes": float(ex["prob_refutes"]),
        "pred_confidence": get_pred_confidence(ex),
        "annotation_id": ex.get("annotation_id"),
        "evidence_set_index": ex.get("evidence_set_index"),
        "evidence_pages": ex.get("evidence_pages", []),
        "evidence_sentence_ids": ex.get("evidence_sentence_ids", []),
        "claim_char_len": len(claim),
        "evidence_char_len": len(evidence_text),
        "claim_word_len": len(claim.split()),
        "evidence_word_len": len(evidence_text.split()),
        "pair_token_len": total_tokens,
        "max_length": max_length,
        "was_truncated_at_train_time": truncated,
    }
    return record


def main():
    args = parse_args()
    project_root = get_project_root()

    default_pred_path = os.path.join(
        project_root, "outputs", "distilbert_oracle_binary", "test_predictions.jsonl"
    )
    default_run_config_path = os.path.join(
        project_root, "outputs", "distilbert_oracle_binary", "run_config.json"
    )
    default_output_dir = os.path.join(
        project_root, "outputs", "distilbert_oracle_binary", "error_analysis"
    )

    pred_path = args.pred_path or default_pred_path
    run_config_path = args.run_config_path or default_run_config_path
    output_dir = args.output_dir or default_output_dir

    ensure_dir(output_dir)

    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"缺少文件: {pred_path}")
    if not os.path.exists(run_config_path):
        raise FileNotFoundError(f"缺少文件: {run_config_path}")

    with open(run_config_path, "r", encoding="utf-8") as f:
        run_config = json.load(f)

    max_length = int(run_config["max_length"])
    model_dir = run_config["output_dir"]

    print("pred_path       =", pred_path)
    print("run_config_path =", run_config_path)
    print("output_dir      =", output_dir)
    print("model_dir       =", model_dir)
    print("max_length      =", max_length)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    rows = list(read_jsonl(pred_path))
    if len(rows) == 0:
        raise ValueError("test_predictions.jsonl 为空。")

    total = len(rows)
    correct = 0
    wrong = 0

    gold_counter = Counter()
    pred_counter = Counter()
    confusion = Counter()

    correct_confidences = []
    wrong_confidences = []

    overall_token_lens = []
    correct_token_lens = []
    wrong_token_lens = []

    overall_trunc_flags = []
    correct_trunc_flags = []
    wrong_trunc_flags = []

    wrong_examples = []
    wrong_by_direction = defaultdict(list)

    for ex in rows:
        gold = ex["gold_label"]
        pred = ex["pred_label"]

        gold_counter[gold] += 1
        pred_counter[pred] += 1
        confusion[(gold, pred)] += 1

        rec = build_error_record(ex, tokenizer, max_length)
        overall_token_lens.append(rec["pair_token_len"])
        overall_trunc_flags.append(int(rec["was_truncated_at_train_time"]))

        is_correct = (gold == pred)
        if is_correct:
            correct += 1
            correct_confidences.append(rec["pred_confidence"])
            correct_token_lens.append(rec["pair_token_len"])
            correct_trunc_flags.append(int(rec["was_truncated_at_train_time"]))
        else:
            wrong += 1
            wrong_confidences.append(rec["pred_confidence"])
            wrong_token_lens.append(rec["pair_token_len"])
            wrong_trunc_flags.append(int(rec["was_truncated_at_train_time"]))

            wrong_examples.append(rec)
            direction = f"{gold}__TO__{pred}"
            wrong_by_direction[direction].append(rec)

    summary = {
        "total_examples": total,
        "correct_examples": correct,
        "wrong_examples": wrong,
        "accuracy_from_predictions": correct / total if total > 0 else 0.0,
        "gold_label_distribution": dict(gold_counter),
        "pred_label_distribution": dict(pred_counter),
        "confusion_counts": {
            "SUPPORTS__TO__SUPPORTS": confusion[("SUPPORTS", "SUPPORTS")],
            "SUPPORTS__TO__REFUTES": confusion[("SUPPORTS", "REFUTES")],
            "REFUTES__TO__SUPPORTS": confusion[("REFUTES", "SUPPORTS")],
            "REFUTES__TO__REFUTES": confusion[("REFUTES", "REFUTES")],
        },
        "error_direction_counts": {
            k: len(v) for k, v in wrong_by_direction.items()
        },
        "confidence_stats": {
            "mean_pred_confidence_correct": safe_mean(correct_confidences),
            "mean_pred_confidence_wrong": safe_mean(wrong_confidences),
            "max_pred_confidence_wrong": max(wrong_confidences) if wrong_confidences else 0.0,
        },
        "token_length_stats": {
            "mean_pair_token_len_overall": safe_mean(overall_token_lens),
            "mean_pair_token_len_correct": safe_mean(correct_token_lens),
            "mean_pair_token_len_wrong": safe_mean(wrong_token_lens),
            "max_pair_token_len_overall": max(overall_token_lens) if overall_token_lens else 0,
            "max_pair_token_len_wrong": max(wrong_token_lens) if wrong_token_lens else 0,
        },
        "truncation_stats": {
            "truncation_rate_overall": safe_mean(overall_trunc_flags),
            "truncation_rate_correct": safe_mean(correct_trunc_flags),
            "truncation_rate_wrong": safe_mean(wrong_trunc_flags),
            "num_truncated_wrong_examples": sum(wrong_trunc_flags),
        },
    }

    # 排序后的错例集合
    wrong_examples_sorted_by_conf = sorted(
        wrong_examples,
        key=lambda x: x["pred_confidence"],
        reverse=True
    )

    wrong_examples_sorted_by_token_len = sorted(
        wrong_examples,
        key=lambda x: x["pair_token_len"],
        reverse=True
    )

    wrong_examples_truncated = [x for x in wrong_examples if x["was_truncated_at_train_time"]]
    wrong_examples_truncated_sorted = sorted(
        wrong_examples_truncated,
        key=lambda x: (x["pred_confidence"], x["pair_token_len"]),
        reverse=True
    )

    # 保存结果
    write_json(os.path.join(output_dir, "summary.json"), summary)
    write_jsonl(os.path.join(output_dir, "wrong_examples_all.jsonl"), wrong_examples)
    write_jsonl(
        os.path.join(output_dir, f"wrong_examples_top{args.top_k}_high_confidence.jsonl"),
        wrong_examples_sorted_by_conf[:args.top_k]
    )
    write_jsonl(
        os.path.join(output_dir, f"wrong_examples_top{args.top_k}_longest.jsonl"),
        wrong_examples_sorted_by_token_len[:args.top_k]
    )
    write_jsonl(
        os.path.join(output_dir, f"wrong_examples_top{args.top_k}_truncated_high_confidence.jsonl"),
        wrong_examples_truncated_sorted[:args.top_k]
    )

    for direction, items in wrong_by_direction.items():
        out_path = os.path.join(output_dir, f"{direction}.jsonl")
        write_jsonl(out_path, items)

    # 终端打印
    print("\n===== ERROR ANALYSIS SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    print("\n===== TOP 3 HIGH-CONFIDENCE WRONG EXAMPLES =====")
    for i, ex in enumerate(wrong_examples_sorted_by_conf[:3], start=1):
        print(f"\n--- Wrong Example #{i} ---")
        print(f"id                = {ex['id']}")
        print(f"gold -> pred       = {ex['gold_label']} -> {ex['pred_label']}")
        print(f"pred_confidence    = {ex['pred_confidence']:.4f}")
        print(f"pair_token_len     = {ex['pair_token_len']}")
        print(f"was_truncated      = {ex['was_truncated_at_train_time']}")
        print(f"claim              = {ex['claim'][:300]}")
        print(f"evidence_text      = {ex['evidence_text'][:500]}")

    print("\nSaved files:")
    print(os.path.join(output_dir, "summary.json"))
    print(os.path.join(output_dir, "wrong_examples_all.jsonl"))
    print(os.path.join(output_dir, f"wrong_examples_top{args.top_k}_high_confidence.jsonl"))
    print(os.path.join(output_dir, f"wrong_examples_top{args.top_k}_longest.jsonl"))
    print(os.path.join(output_dir, f"wrong_examples_top{args.top_k}_truncated_high_confidence.jsonl"))


if __name__ == "__main__":
    main()