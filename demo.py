"""教学示例：人工编写的小样本，仅用于理解流程，不作为项目评测。"""
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 第一步：提供带标签的示例。
examples = {
    "体育": ["球队赢得足球比赛冠军", "篮球球员投篮得分", "运动员参加田径比赛", "教练带领球队训练", "网球选手晋级决赛", "游泳比赛打破纪录"],
    "科技": ["人工智能模型发布", "芯片公司研发新处理器", "软件开发需要编程", "机器人使用智能算法", "手机搭载新款芯片", "计算机技术推动软件创新"],
    "财经": ["股票市场今日上涨", "公司公布季度利润", "银行调整贷款利率", "投资者关注股票价格", "企业营收增长", "基金投资面临市场风险"],
}
texts = [text for items in examples.values() for text in items]
labels = [label for label, items in examples.items() for _ in items]

# 第二步：文字转成数字特征，再学习特征与类别的关系。
# 按字符提取特征，避免这个入门例子额外依赖中文分词器。
model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000, random_state=42),
)
model.fit(texts, labels)

# 第三步：预测未参与训练的句子。
queries = sys.argv[1:] or ["足球球队参加比赛", "人工智能芯片研发", "股票投资与银行贷款"]
for query, label in zip(queries, model.predict(queries)):
    print(f"{query} → {label}")
print("\n注意：这只是18条人工样本的流程演示，不代表真实分类效果。")
