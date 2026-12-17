# 中文文本分类与模型对比

当前版本：网页默认使用约35.6MB的预训练StaticKD 17类模型，支持标题、正文、仅标题与标题加正文的并排结果，也可切换旧15类模型。模型由上游训练，本项目负责本地适配与实验。诊断结果见 [本地实验报告](reports/iptc_experiment.md)。
可运行 `pip install -r requirements-iptc.txt`、`python download_statickd.py`、`python evaluate_iptc.py` 复现实验；第三方来源见 [署名说明](THIRD_PARTY.md)。

项目规范见 [新闻分类标准 v1.0](CLASSIFICATION_STANDARD.md)：采用 IPTC Media Topics 2026-10-16 中文快照，17个一级主题。地域与复核状态仍是目标规范，尚未由网页模型自动识别。完整层级在 `config/taxonomy.json`。自主17类训练数据尚未补齐，现阶段使用第三方预训练模型。

新标准的数据盘点：训练侧合并为222,202条唯一文本，17类候选覆盖见 [盘点报告](reports/topic_coverage.md)。已抽出170条待审核样本，并记录 [首批34条AI审核观察](reports/first_review_findings.md)。所有建议均未作为人工金标准或新模型训练数据。

补充来源已有实际样本：258篇外部中文评测候选（仅7类，非逐篇人工标签）和38篇维基新闻候选，其中23篇日期模板为2024年起；详见 [来源核验报告](reports/supplement_sources.md)。新数据均未加入训练，17类训练仍未完成。

23篇近期正文已完成启发式清理，6项清理测试通过；AI按标题和导语给出12条暂定标签，11条待复核，详见 [诊断集准备记录](reports/diagnostic_preparation.md)。这不是人工金标准，尚不能用来报告正式准确率。

第一阶段完成 TNEWS 传统模型训练、验证集对比和错误统计；后续阶段完成预训练模型适配及本地演示。

第二阶段下载并审计了包含时政、社会的 THUCNews 第三方标题子集；没有直接用其旧标签训练IPTC模型。
运行 `python prepare_thucnews.py` 可准备新数据，清洗后训练/验证/测试分别为178,689 / 9,981 / 9,983条，其中训练时政类17,969条。
数据选择及局限见 [数据选择说明](reports/dataset_selection.md)，审计数值和版本哈希见 `reports/thucnews_data_audit.json`。

## 已发现的范围问题

旧15个类别没有国内时政类，也没有其他/未知类。新17类包含政治，但仍会从已有类别中强制选择，尚无经验证的范围外拒识能力。
自拟样例诊断见 [类别覆盖诊断](reports/scope_diagnosis.md)，可运行 `python diagnose_scope.py` 复现。
这些少量人工样例不构成总体准确率评测。界面已说明范围限制，但尚未实现范围外输入拒识。

## 本地演示页面

已生成模型时，在项目目录运行 `python app.py`，浏览器打开 http://127.0.0.1:8765 。Windows 也可用 `powershell -ExecutionPolicy Bypass -File start.ps1` 启动。
只运行新17类演示：安装 `requirements-iptc.txt`，运行 `python download_statickd.py`，再启动服务；无需先训练旧模型。
需要旧模型对照时，再运行下载TNEWS、训练和模型对比脚本。
正文最多20000字符，标题最多500字符。新模型按其分词器规范处理文本，仅使用前1024个词元；旧模型继续使用原先NFKC规范化和空白移除。
有正文时可同时显示标题加正文和仅标题的结果；旧模型只接收标题，不静默拼接正文。
仅标题或较短正文会显示适用范围提示，前三候选不显示未经校准的正确率。
新模型耗时包含分词、不含模型加载；旧模型耗时仅含分类器计算，两者不作为公平性能对比。
启动后运行 `python test_web.py` 可做HTTP冒烟检查，指定非默认端口时使用 `--port`。
服务仅监听本机地址，按 Ctrl+C 停止。

## 验证集模型对比

运行 `python compare_models.py`，在相同训练/验证划分及相同 TF-IDF 特征上比较逻辑回归与线性 SVM。
验证集结果：逻辑回归 Accuracy 53.49%、Macro-F1 49.60%；线性 SVM Accuracy 53.07%、Macro-F1 51.34%。
以验证集 Macro-F1 为选择标准，暂选线性 SVM；本轮未评测其保留集表现。
分析见 [验证集报告](reports/validation_analysis.md)，数值见 `reports/validation_comparison.json`。
线性 SVM 的准确率稍低，Macro-F1 稍高，不能笼统称为全面提升。

## 第一轮真实实验

数据来源：[CLUE TNEWS](https://github.com/CLUEbenchmark/CLUE)。下载地址采用[官方训练脚本](https://github.com/CLUEbenchmark/CLUE/blob/master/baselines/models/bert/run_classifier_tnews.sh)中的公开地址。
数据使用应遵守上游要求；未确认原始新闻文本可自由再分发，因此本仓库仅提供下载代码，不提交原始数据和错误案例原文。项目代码的许可不覆盖上游数据。

数据处理：NFKC 规范化、移除空白、删除空文本；相同文本保留一份，标签冲突的文本组删除。
官方 dev 中出现的文本从训练侧移除，再将官方 train 以随机种子 42 分层拆分成 90% 训练、10% 验证。
TF-IDF 词表和权重只从训练部分拟合。

| 数据部分 | 清洗后样本数 | 用途 |
|---|---:|---|
| 训练 | 43,513 | 学习词表及模型参数 |
| 验证 | 4,835 | 后续模型选择与调参 |
| 本地保留评测 | 9,736 | 来自官方 dev，用于报告结果 |

本地保留评测结果（15 类）：

| 方法 | Accuracy | Macro-F1 |
|---|---:|---:|
| 总猜训练集中最多的类别 | 10.87% | 1.31% |
| 字符级 TF-IDF + 逻辑回归 | 52.44% | 49.45% |

验证集准确率为 53.49%。Macro-F1 是先计算每个类别的 F1 再平均，让小类别也占相同权重。
这些是本项目清洗后数据上的本地结果，**不是 CLUE 官方测试集或排行榜成绩**，不能直接与官方榜单比较。
后续模型配置只基于验证集选择，不根据保留评测分数反复调参。

复现：在安装依赖后运行：

```powershell
python download_data.py
python train_baseline.py
```

完整指标、每类指标、数据哈希保存在 `reports/baseline_metrics.json`；混淆矩阵保存在 `reports/confusion_matrix.csv`。
模型保存在 `models/baseline.joblib`，错误案例在 `data/errors.json`，均不提交 Git。
首轮在当前电脑 CPU 上训练约 16.8 秒，硬件及运行环境会影响耗时。

## 运行当前示例

需要 Python 3.12，在虚拟环境中安装 `requirements.txt` 后执行：

```powershell
python demo.py
python demo.py "人工智能技术推动芯片研发"
```

流程：带标签文本 → 字符级 TF-IDF 特征 → 逻辑回归 → 预测类别。

示例使用18条人工编写的体育、科技、财经文本，只用于学习流程。
输出示例不构成准确率评测，也不能据此描述模型的泛化能力。

## 后续计划

- 选择允许使用的公开中文分类数据集，记录来源和使用条件。
- 检查重复数据，固定训练、验证和测试划分。
- 建立传统模型基线，报告 accuracy、macro-F1 和混淆矩阵。
- 在相同数据划分上比较预训练模型，分析错误和速度。
- 完成演示界面及复现说明。
