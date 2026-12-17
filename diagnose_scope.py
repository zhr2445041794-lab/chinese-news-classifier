"""自拟标题的定性诊断，不是随机抽样测试或准确率评测。"""
import json
import sys

from app import LABELS, classify
from train_baseline import ROOT

PROBES = [
    ("国内政务", "某省公布新一届政府领导班子名单"),
    ("国内政策", "有关部门就行政审批制度改革征求公众意见"),
    ("国内立法", "全国人大常委会审议法律修订草案"),
    ("国际外交", "两国外长举行会谈讨论双边外交关系"),
    ("体育对照", "中国女排赢得比赛冠军"),
    ("科技对照", "芯片公司发布新一代人工智能处理器"),
]

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for topic, text in PROBES:
        outputs = {model: classify({"text": text, "model": model})["label"] for model in ("logistic", "svm")}
        rows.append({"topic": topic, "text": text, **outputs})
    report = {"source": "人工自拟，非真实新闻，不是用户提供的失败案例", "purpose": "检查类别覆盖和强制归类行为，不能据此估计总体准确率", "available_labels": list(LABELS.values()), "probes": rows}
    (ROOT / "reports" / "scope_diagnosis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 类别覆盖诊断", "", "以下全部为人工自拟标题，非真实新闻，也不是用户提供的失败案例。", "仅作定性检查，样本极少且非随机，不统计准确率。", "", "| 主题 | 自拟标题 | 逻辑回归 | SVM |", "|---|---|---|---|"]
    lines += [f"| {r['topic']} | {r['text']} | {r['logistic']} | {r['svm']} |" for r in rows]
    lines += ["", "## 可以确认的问题", "", "- 标签中没有国内时政/政务类，也没有其他或未知类。", "- 只要存在已知文字特征，当前程序就会输出15类之一，没有判断输入是否属于这些类别。", "- 因而目前只能称为限定15类的分类实验，不能承诺通用新闻识别。", "- 单纯微调更强的模型无法增加缺失类别；需要先确定任务边界，并匹配数据。", "- 增加拒识需要独立的范围外样本及阈值评估；不能随意把模型分数当作可靠置信度。", "", "## 尚不能确认", "", "- 尚未收到用户实际输入，不能判断具体案例的原因。", "- 这些定性样例不能证明所有时政新闻都会错，也不能证明某个模型总体更好。", ""]
    (ROOT / "reports" / "scope_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:14]))

if __name__ == "__main__":
    main()
