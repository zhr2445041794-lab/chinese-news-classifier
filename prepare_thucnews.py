"""下载并审计第三方 THUCNews 标题子集；不复用上游模型代码。"""
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
REPO = "649453932/Chinese-Text-Classification-Pytorch"
NAMES = ["财经", "房产", "股票", "教育", "科技", "社会", "时政", "体育", "游戏", "娱乐"]

def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "text-classifier-learning-project"}), timeout=120) as response:
        return response.read()

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    target = ROOT / "data" / "thucnews"
    raw = target / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    source_path = raw / "source.json"
    if source_path.exists():
        revision = json.loads(source_path.read_text(encoding="utf-8"))["revision"]
    else:
        revision = json.loads(fetch(f"https://api.github.com/repos/{REPO}/commits/master"))["sha"]
    base = f"https://raw.githubusercontent.com/{REPO}/{revision}"
    hashes = {}
    for filename in ("class.txt", "train.txt", "dev.txt", "test.txt"):
        path = raw / filename
        if not path.exists():
            path.write_bytes(fetch(f"{base}/THUCNews/data/{filename}"))
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    for filename in ("README.md", "LICENSE"):
        path = raw / filename
        if not path.exists():
            path.write_bytes(fetch(f"{base}/{filename}"))
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    source = {"repository": f"https://github.com/{REPO}", "revision": revision, "sha256": hashes, "upstream": "https://github.com/thunlp/THUCTC", "license_note": "Mirror LICENSE is MIT for software. README badge mentions Anti-996. Neither establishes independent permission to redistribute original news text. Raw data stays local."}
    source_path.write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    expected = ["finance", "realty", "stocks", "education", "science", "society", "politics", "sports", "game", "entertainment"]
    assert (raw / "class.txt").read_text(encoding="utf-8-sig").splitlines() == expected
    grouped = defaultdict(list)
    original = {}
    empty = Counter()
    for split in ("train", "dev", "test"):
        lines = (raw / f"{split}.txt").read_text(encoding="utf-8-sig").splitlines()
        original[split] = len(lines)
        for number, line in enumerate(lines, 1):
            text, label = line.rsplit("\t", 1)
            if not label.isdigit() or not 0 <= int(label) < len(NAMES):
                raise ValueError(f"Invalid label at {split}:{number}")
            text = "".join(unicodedata.normalize("NFKC", text).split())
            if text:
                grouped[text].append((split, label))
            else:
                empty[split] += 1
    splits = {name: [] for name in original}
    conflicts = 0
    cross_split = 0
    rank = {"train": 0, "dev": 1, "test": 2}
    for text, entries in grouped.items():
        if len({label for _, label in entries}) > 1:
            conflicts += 1
            continue
        if len({split for split, _ in entries}) > 1:
            cross_split += 1
        # 重复文本只保留一条，优先保留测试侧，其次验证侧。
        split, label = max(entries, key=lambda item: rank[item[0]])
        splits[split].append({"sentence": text, "label": label})
    for split, rows in splits.items():
        with (target / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert not {r["sentence"] for r in splits[a]} & {r["sentence"] for r in splits[b]}
    audit = {"source": source, "original_sizes": original, "empty_rows": dict(empty), "conflicting_texts_removed": conflicts, "cross_split_duplicate_texts": cross_split, "prepared": {split: {"size": len(rows), "class_counts": dict(Counter(NAMES[int(row['label'])] for row in rows))} for split, rows in splits.items()}, "test_policy": "Only audited for schema/duplicates. No model evaluation or tuning on test in this step."}
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "thucnews_data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"revision": revision, "original_sizes": original, "prepared_sizes": {k: len(v) for k, v in splits.items()}, "conflicts": conflicts, "cross_split_duplicates": cross_split, "politics_counts": {k: sum(r['label']=='6' for r in v) for k,v in splits.items()}}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
