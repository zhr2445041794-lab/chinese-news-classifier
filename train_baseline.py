"""固定一次实验：官方 train 拆分训练/验证；官方 dev 作本地保留评测集。"""
import csv
import hashlib
import json
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

def clean(rows):
    groups = defaultdict(list)
    for row in rows:
        text = "".join(unicodedata.normalize("NFKC", row["sentence"]).split())
        if text:
            groups[text].append(str(row["label"]))
    result = [(text, labels[0]) for text, labels in groups.items() if len(set(labels)) == 1]
    return result, {"input": len(rows), "kept": len(result), "conflicting_texts": sum(len(set(v)) > 1 for v in groups.values())}

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw = ROOT / "data" / "raw"
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    train_pool, train_stats = clean(read_rows(raw / "train.json"))
    heldout, test_stats = clean(read_rows(raw / "dev.json"))
    # 重叠文本从训练侧移除，保留评测数据独立性。
    heldout_texts = {text for text, _ in heldout}
    overlap = sum(text in heldout_texts for text, _ in train_pool)
    train_pool = [(text, label) for text, label in train_pool if text not in heldout_texts]
    train, validation = train_test_split(train_pool, test_size=0.1, random_state=42, stratify=[y for _, y in train_pool])
    splits = {"train": train, "validation": validation, "heldout": heldout}
    for name, rows in splits.items():
        with (ROOT / "data" / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for text, label in rows:
                stream.write(json.dumps({"sentence": text, "label": label}, ensure_ascii=False) + "\n")
    train_x, train_y = zip(*train)
    test_x, test_y = zip(*heldout)
    labels = sorted(set(train_y))
    names = {row["label"]: row.get("label_desc", row["label"]) for row in read_rows(raw / "labels.json")}
    model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True), LogisticRegression(max_iter=300, random_state=42))
    start = time.perf_counter()
    with threadpool_limits(limits=2):
        model.fit(train_x, train_y)
    fit_seconds = time.perf_counter() - start
    val_pred = model.predict([x for x, _ in validation])
    start = time.perf_counter()
    predicted = model.predict(test_x)
    predict_seconds = time.perf_counter() - start
    dummy = DummyClassifier(strategy="most_frequent").fit([[0]] * len(train_y), train_y)
    dummy_pred = dummy.predict([[0]] * len(test_y))
    metrics = {
        "seed": 42, "protocol": "official train -> 90% train / 10% validation; official dev -> local heldout; NOT official leaderboard test",
        "cleaning": {"train": train_stats, "dev": test_stats, "overlap_removed_from_train": overlap},
        "splits": {k: {"size": len(v), "classes": dict(Counter(y for _, y in v))} for k, v in splits.items()},
        "validation_accuracy": accuracy_score([y for _, y in validation], val_pred),
        "heldout_accuracy": accuracy_score(test_y, predicted), "heldout_macro_f1": f1_score(test_y, predicted, average="macro"),
        "majority_accuracy": accuracy_score(test_y, dummy_pred), "majority_macro_f1": f1_score(test_y, dummy_pred, average="macro", zero_division=0),
        "fit_seconds": fit_seconds, "predict_seconds_total": predict_seconds,
        "data_hashes": {name: hashlib.sha256((raw / name).read_bytes()).hexdigest() for name in ("train.json", "dev.json")},
        "classification_report": classification_report(test_y, predicted, labels=labels, target_names=[names[k] for k in labels], output_dict=True, zero_division=0),
    }
    (reports / "baseline_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (reports / "confusion_matrix.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true / predicted"] + [names[k] for k in labels])
        for label, values in zip(labels, confusion_matrix(test_y, predicted, labels=labels)):
            writer.writerow([names[label]] + values.tolist())
    # 原文留在被 Git 忽略的 data 目录，后续人工分析错误。
    errors = [{"sentence": x, "true": names[y], "predicted": names[p]} for x, y, p in zip(test_x, test_y, predicted) if y != p]
    (ROOT / "data" / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump({"pipeline": model, "label_names": names}, ROOT / "models" / "baseline.joblib")
    print(json.dumps({k: metrics[k] for k in ("validation_accuracy", "heldout_accuracy", "heldout_macro_f1", "majority_accuracy", "fit_seconds")}, indent=2))
    print("Split sizes:", {k: len(v) for k, v in splits.items()})

if __name__ == "__main__":
    main()
