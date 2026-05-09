import os
import json
import glob
from collections import Counter
from typing import Dict, List, Tuple

from tqdm import tqdm


LABEL_MAP = {
    "SUPPORTS": 0,
    "REFUTES": 1,
}


# =========================
# 1. 路径配置（只改这里）
# =========================

# 8307_v3/data/fever/program/prepare_fever_binary_oracle.py
PROGRAM_DIR = os.path.dirname(os.path.abspath(__file__))

# 8307_v3/data/fever/
FEVER_DIR = os.path.abspath(os.path.join(PROGRAM_DIR, ".."))

# 8307_v3/data/fever/raw/
RAW_DIR = os.path.join(FEVER_DIR, "raw")

# 8307_v3/data/fever/wiki-pages/
WIKI_DIR = os.path.join(FEVER_DIR, "wiki-pages")

# 8307_v3/data/fever/processed/oracle_binary/
OUT_DIR = os.path.join(FEVER_DIR, "processed", "oracle_binary")

TRAIN_FILE = os.path.join(RAW_DIR, "train.jsonl")
VAL_FILE = os.path.join(RAW_DIR, "val.jsonl")
TEST_FILE = os.path.join(RAW_DIR, "test.jsonl")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, rows: List[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_wiki_lines(lines_str: str) -> Dict[int, str]:
    """
    wiki-pages 里的 lines 字段大致长这样：
    0\tSentence A
    1\tSentence B
    ...
    这里只取 sentence_id -> sentence_text
    """
    sent_map = {}

    if not lines_str:
        return sent_map

    for row in lines_str.split("\n"):
        row = row.strip()
        if not row:
            continue

        parts = row.split("\t")
        if len(parts) < 2:
            continue

        sid_str = parts[0].strip()
        try:
            sid = int(sid_str)
        except ValueError:
            continue

        sent_text = parts[1].strip()
        if sent_text:
            sent_map[sid] = sent_text

    return sent_map


def extract_evidence_sets(example: dict) -> List[dict]:
    """
    官方 FEVER jsonl 的 evidence 是嵌套列表。
    每个 evidence set 代表一组能够支持/反驳该 claim 的证据句。

    返回格式：
    [
      {
        "annotation_id": 123,
        "items": [("Wiki_Page_A", 7), ("Wiki_Page_B", 3)]
      },
      ...
    ]
    """
    raw_sets = example.get("evidence", [])
    cleaned_sets = []

    if not isinstance(raw_sets, list):
        return cleaned_sets

    for ev_set in raw_sets:
        if not isinstance(ev_set, list):
            continue

        annotation_id = None
        items = []
        seen = set()

        for ev_item in ev_set:
            if not isinstance(ev_item, list):
                continue
            if len(ev_item) < 4:
                continue

            # FEVER 官方常见格式:
            # [annotation_id, evidence_id, wiki_url, sentence_id]
            ann = ev_item[0]
            page = ev_item[2]
            sid = ev_item[3]

            if annotation_id is None and isinstance(ann, int):
                annotation_id = ann

            if not isinstance(page, str):
                continue

            try:
                sid = int(sid)
            except (TypeError, ValueError):
                continue

            key = (page, sid)
            if key in seen:
                continue
            seen.add(key)

            items.append((page, sid))

        if len(items) > 0:
            cleaned_sets.append({
                "annotation_id": annotation_id,
                "items": items,
            })

    return cleaned_sets


def load_split_and_collect_pages(path: str, split_name: str) -> Tuple[List[dict], set]:
    rows = []
    needed_pages = set()

    for ex in tqdm(read_jsonl(path), desc=f"Reading {split_name}"):
        label = ex.get("label")
        if label not in LABEL_MAP:
            continue

        claim = ex.get("claim", "")
        claim_id = ex.get("id", None)

        if claim_id is None or not claim:
            continue

        evidence_sets = extract_evidence_sets(ex)
        if len(evidence_sets) == 0:
            continue

        rows.append({
            "id": int(claim_id),
            "claim": claim,
            "label": label,
            "label_id": LABEL_MAP[label],
            "evidence_sets": evidence_sets,
        })

        for ev_set in evidence_sets:
            for page, sid in ev_set["items"]:
                needed_pages.add(page)

    return rows, needed_pages


def build_wiki_cache(wiki_dir: str, needed_pages: set) -> Dict[str, Dict[int, str]]:
    """
    只缓存当前 train/val/test 真正需要用到的 wiki page。
    """
    wiki_cache = {}
    wiki_files = sorted(glob.glob(os.path.join(wiki_dir, "*.jsonl")))

    if len(wiki_files) == 0:
        raise FileNotFoundError(
            f"在 {wiki_dir} 下没有找到任何 .jsonl 文件，请检查 wiki-pages 是否已正确解压。"
        )

    found = 0
    total_needed = len(needed_pages)

    for wiki_file in tqdm(wiki_files, desc="Scanning wiki-pages files"):
        with open(wiki_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                ex = json.loads(line)
                page_id = ex.get("id")

                if page_id in needed_pages and page_id not in wiki_cache:
                    wiki_cache[page_id] = parse_wiki_lines(ex.get("lines", ""))
                    found += 1

        if found % 2000 == 0 and found > 0:
            print(f"[wiki] found {found}/{total_needed} needed pages")

        if found == total_needed:
            break

    print(f"[wiki] final found pages: {found}/{total_needed}")
    return wiki_cache


def build_oracle_examples(split_rows: List[dict], wiki_cache: Dict[str, Dict[int, str]], split_name: str) -> List[dict]:
    """
    每个 evidence set 生成一条训练样本：
    claim + 该 set 中的 gold evidence -> label
    """
    processed = []
    skipped_empty = 0

    for ex in tqdm(split_rows, desc=f"Building {split_name} oracle examples"):
        claim_id = ex["id"]
        claim = ex["claim"]
        label = ex["label"]
        label_id = ex["label_id"]

        for ev_set_idx, ev_set in enumerate(ex["evidence_sets"]):
            annotation_id = ev_set["annotation_id"]
            items = ev_set["items"]

            evidence_texts = []
            evidence_pages = []
            evidence_sentence_ids = []
            seen = set()

            for page, sid in items:
                sent_map = wiki_cache.get(page, {})
                sent_text = sent_map.get(sid, "").strip()

                if not sent_text:
                    continue

                key = (page, sid)
                if key in seen:
                    continue
                seen.add(key)

                evidence_texts.append(sent_text)
                evidence_pages.append(page)
                evidence_sentence_ids.append(sid)

            if len(evidence_texts) == 0:
                skipped_empty += 1
                continue

            processed.append({
                "id": claim_id,
                "claim": claim,
                "label": label,
                "label_id": label_id,
                "annotation_id": annotation_id,
                "evidence_set_index": ev_set_idx,
                "evidence_text": " [SEP] ".join(evidence_texts),
                "evidence_pages": evidence_pages,
                "evidence_sentence_ids": evidence_sentence_ids,
                "num_evidence_sentences": len(evidence_texts),
            })

    print(f"[{split_name}] skipped empty evidence sets = {skipped_empty}")
    return processed


def print_stats(name: str, data: List[dict]):
    label_counter = Counter()
    ev_len_counter = Counter()

    for ex in data:
        label_counter[ex["label"]] += 1
        ev_len_counter[ex["num_evidence_sentences"]] += 1

    print(f"\n===== {name} stats =====")
    print(f"num_examples = {len(data)}")
    print(f"label_count = {dict(label_counter)}")
    print(f"num_evidence_sentences distribution (first 10) = {sorted(ev_len_counter.items())[:10]}")

    if len(data) > 0:
        print(f"\n[{name}] sample example:")
        print(json.dumps(data[0], ensure_ascii=False, indent=2)[:1200])


def check_paths():
    for path in [TRAIN_FILE, VAL_FILE, TEST_FILE]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"缺少文件: {path}")

    if not os.path.isdir(WIKI_DIR):
        raise FileNotFoundError(f"缺少目录: {WIKI_DIR}")


def main():
    check_paths()
    ensure_dir(OUT_DIR)

    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("RAW_DIR      =", RAW_DIR)
    print("WIKI_DIR     =", WIKI_DIR)
    print("OUT_DIR      =", OUT_DIR)

    # 1) 读取 train / val / test，并收集需要的 wiki page
    train_rows, train_pages = load_split_and_collect_pages(TRAIN_FILE, "train")
    val_rows, val_pages = load_split_and_collect_pages(VAL_FILE, "val")
    test_rows, test_pages = load_split_and_collect_pages(TEST_FILE, "test")

    needed_pages = train_pages | val_pages | test_pages
    print(f"\nTotal unique needed wiki pages = {len(needed_pages)}")

    # 2) 扫描 wiki-pages，只保留需要的页面
    wiki_cache = build_wiki_cache(WIKI_DIR, needed_pages)

    # 3) 构造 oracle 二分类数据
    train_data = build_oracle_examples(train_rows, wiki_cache, "train")
    val_data = build_oracle_examples(val_rows, wiki_cache, "val")
    test_data = build_oracle_examples(test_rows, wiki_cache, "test")

    # 4) 保存
    train_out = os.path.join(OUT_DIR, "train.jsonl")
    val_out = os.path.join(OUT_DIR, "val.jsonl")
    test_out = os.path.join(OUT_DIR, "test.jsonl")

    write_jsonl(train_out, train_data)
    write_jsonl(val_out, val_data)
    write_jsonl(test_out, test_data)

    # 5) 打印统计
    print_stats("train", train_data)
    print_stats("val", val_data)
    print_stats("test", test_data)

    print("\nDone.")
    print("Saved files:")
    print(train_out)
    print(val_out)
    print(test_out)


if __name__ == "__main__":
    main()