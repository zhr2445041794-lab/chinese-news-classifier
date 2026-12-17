"""固定特征，对比逻辑回归与线性 SVM；本步骤不读取保留评测集。"""
import json
import sys
import time
from collections import Counter

import joblib
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from train_baseline import ROOT, read_rows

ZH = {"100": "故事", "101": "文化", "102": "娱乐", "103": "体育", "104": "财经", "106": "房产", "107": "汽车", "108": "教育", "109": "科技", "110": "军事", "112": "旅游", "113": "国际", "114": "股票", "115": "农业", "116": "游戏"}

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    train = read_rows(ROOT / "data" / "train.jsonl")
    validation = read_rows(ROOT / "data" / "validation.jsonl")
    train_texts = [r["sentence"] for r in train]
    val_texts = [r["sentence"] for r in validation]
    assert not set(train_texts) & set(val_texts), "Train/validation overlap"
    train_y = [r["label"] for r in train]
    val_y = [r["label"] for r in validation]
    labels = sorted(set(train_y))
    bundle = joblib.load(ROOT / "models" / "baseline.joblib")
    baseline = bundle["pipeline"]
    vectorizer = baseline.steps[0][1]
    train_x = vectorizer.transform(train_texts)
    val_x = vectorizer.transform(val_texts)
    svm = LinearSVC(C=1.0, random_state=42, max_iter=3000)
    start = time.perf_counter()
    with threadpool_limits(limits=2):
        svm.fit(train_x, train_y)
    svm_seconds = time.perf_counter() - start
    predictions = {"TF-IDF + LogisticRegression": baseline.steps[1][1].predict(val_x), "TF-IDF + LinearSVC": svm.predict(val_x)}
    results = {}
    for name, pred in predictions.items():
        results[name] = {"accuracy": accuracy_score(val_y, pred), "macro_f1": f1_score(val_y, pred, average="macro"), "classification_report": classification_report(val_y, pred, labels=labels, output_dict=True, zero_division=0)}
    winner = max(results, key=lambda name: results[name]["macro_f1"])
    selected_pred = predictions[winner]
    (ROOT / "reports" / "validation_comparison.json").write_text(json.dumps({"selection_metric": "validation macro-F1", "results": results, "selected": winner, "svm_classifier_fit_seconds": svm_seconds, "note": "SVM classifier fit excludes shared TF-IDF fitting; no heldout evaluation in this step"}, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump({"pipeline": make_pipeline(vectorizer, svm), "label_names": bundle["label_names"]}, ROOT / "models" / "linear_svm.joblib")
    joblib.dump(bundle if winner.endswith("LogisticRegression") else {"pipeline": make_pipeline(vectorizer, svm), "label_names": bundle["label_names"]}, ROOT / "models" / "selected.joblib")
    errors = [{"sentence": x, "true": ZH[y], "predicted": ZH[p]} for x, y, p in zip(val_texts, val_y, selected_pred) if y != p]
    (ROOT / "data" / "validation_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    pairs = Counter((y, p) for y, p in zip(val_y, selected_pred) if y != p)
    lines = ["# 验证集模型对比与错误分析", "", "训练 43,513 条，验证 4,835 条；两种模型共享仅在训练集拟合的字符级 TF-IDF。", "", "本轮只比较两个预先固定的模型配置，以验证集 Macro-F1 选择模型。未读取本地保留评测集。", "", "| 模型 | 验证 Accuracy | 验证 Macro-F1 |", "|---|---:|---:|"]
    for name, metrics in results.items():
        lines.append(f"| {name} | {metrics['accuracy']:.2%} | {metrics['macro_f1']:.2%} |")
    lines += ["", f"按验证集 Macro-F1 选择：**{winner}**。结果仅说明当前划分上的表现，不代表所有数据上都会更好。", "", "## 所选模型 F1 最低的五个类别", "", "| 类别 | 验证样本数 | F1 |", "|---|---:|---:|"]
    report = results[winner]["classification_report"]
    for label in sorted(labels, key=lambda label: report[label]["f1-score"])[:5]:
        lines.append(f"| {ZH[label]} | {int(report[label]['support'])} | {report[label]['f1-score']:.2%} |")
    lines += ["", "## 最常见的五种误判（有方向）", "", "| 真实类别 | 被预测为 | 数量 |", "|---|---|---:|"]
    for (true, pred), count in pairs.most_common(5):
        lines.append(f"| {ZH[true]} | {ZH[pred]} | {count} |")
    lines += ["", "## 如何解释", "", "- Accuracy 统计整体分对比例；Macro-F1 给每个类别同等权重，可补充观察小类别表现。", "- 上表是统计观察，不能仅凭类别数量或混淆矩阵断定错误原因。", "- 下一步在本地查看 `data/validation_errors.json`，判断标题信息不足、类别边界重叠或关键词误导等可能原因。", "- 本轮没有人工修改标签，也没有根据保留评测结果调参。", "- 错误案例含上游文本，保留在被 Git 忽略的 data 目录。", ""]
    (ROOT / "reports" / "validation_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print("Worst classes:", [(ZH[k], round(report[k]['f1-score'], 4)) for k in sorted(labels, key=lambda k: report[k]['f1-score'])[:5]])
    print("Top confusion:", [(ZH[y], ZH[p], n) for (y, p), n in pairs.most_common(5)])

if __name__ == "__main__":
    main()
