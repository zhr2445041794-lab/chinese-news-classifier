# 中文新闻分类实验室

一个可在普通电脑CPU上运行的新闻主题分类与模型对比项目：支持IPTC 17类、标题/正文对照、传统分类基线，以及可追溯的数据诊断。

**模型来源透明：**17类功能使用上游StaticKD预训练模型；本项目完成本地推理适配、中文主题映射、数据清理、网页及实验。逻辑回归和线性SVM基线由本项目在TNEWS上训练。本项目没有自主训练StaticKD，也没有提出新的分类算法。

## 功能

- 输入中文标题和正文，预测17个新闻主题，查看前三候选。
- 同时展示仅标题与标题加正文的预测，观察上下文影响。
- 切换TNEWS旧15类传统模型对照；正文不发送给旧模型。
- 记录数据来源、版本哈希、重复检查、参考标签来源及失败案例。
- 全部本地推理，无付费API，日常演示无需GPU。

模型仍可能误判；尚未完成可靠的未知类拒识和中文概率校准。仅标题属于预训练模型的范围外用法。

## 快速运行

需要Python 3.12。首次安装需联网下载依赖及约35.6MB模型/分词器；后续推理不联网。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-iptc.txt
.\.venv\Scripts\python.exe download_statickd.py
.\.venv\Scripts\python.exe app.py
```

浏览器打开 **http://127.0.0.1:8765**，按Ctrl+C停止。
已有本地环境可运行 `powershell -ExecutionPolicy Bypass -File start.ps1`。
启动时指定其他端口：`python app.py --port 8766`。

模型权重、新闻原文、生成的数据和环境均不包含在Git仓库中。

## 实验结果与限制

| 实验 | 结果 | 参考标签与限制 |
|---|---|---|
| TNEWS逻辑回归，4835条验证集 | Accuracy 53.49%，Macro-F1 49.60% | 旧15类，字符级TF-IDF |
| TNEWS线性SVM，同一验证集 | Accuracy 53.07%，Macro-F1 51.34% | 与逻辑回归同划分、同特征 |
| StaticKD，258篇中文全文 | 与参考标签一致率74.42% | 媒体频道映射标签，只有7类，非逐篇人工金标准 |
| 网页短测，20条、17类，仅标题 | 与AI参考主类别一致16/20 | 按主题选取，非随机抽样 |
| 同样20条，标题+中文摘要 | 与AI参考主类别一致18/20 | AI转述和标注，不是全文或独立人工准确率 |

不同数据集和类别体系不能直接比较高低。上述实验都不足以证明完整17类的实际准确率。

短测参考类别在预测前固定，所有失败样本保留。摘要模式中，停火报道被判灾难，电影节奖项被判人性；后者存在奖项与文娱主题的边界争议。本项目保留预设主标签，没有事后改标签提高分数。

- [20条多主题网页实测：逐条结果与新闻来源](reports/news_variety_results.md)
- [17类预训练模型离线实验](reports/iptc_experiment.md)
- [原始基线的验证集对比与错误分析](reports/validation_analysis.md)
- [分类标准与边界](CLASSIFICATION_STANDARD.md)
- [数据补充来源与局限](reports/supplement_sources.md)

## 检查

使用当前虚拟环境的Python运行：

```powershell
python -m unittest test_clean_wikinews
# 先另开终端启动app.py，再检查网页接口：
python test_web.py
python test_news_variety.py
```

非默认端口可给后两个脚本追加 `--port 8766`。
6项正文清理测试覆盖导航模板、内联词语、嵌套图片说明及来源章节等；HTTP检查覆盖新旧模型、长正文和6类无效输入。
本轮没有浏览器点击或视觉布局自动化验收。

## 复现传统模型

先安装 `requirements.txt`，然后运行：

```powershell
python download_data.py
python train_baseline.py
python compare_models.py
```

训练脚本去重、移除标签冲突文本，隔离评测集重叠文本。官方train按种子42分层拆为训练/验证，官方dev保留作本地评测，不能称为CLUE官方测试成绩。

## 文件入口

| 文件 | 作用 |
|---|---|
| `app.py` / `index.html` | 本机HTTP服务与演示页面 |
| `iptc_model.py` / `download_statickd.py` | 固定版本模型下载及推理适配 |
| `config/taxonomy.json` | IPTC官方中文层级、来源、版本与哈希 |
| `config/news_smoke_cases.json` | 固定短测案例、参考类别和新闻源链接 |
| `train_baseline.py` / `compare_models.py` | 传统模型训练与验证集对比 |
| `clean_wikinews.py` | 开放许可候选正文清理 |
| `reports/` | 数据审计、实验结果和逐阶段记录 |

后续工作：复核独立人工标签、补齐弱类、检查近重复与同事件泄漏、评估标题长度和繁简体影响，再研究拒识和模型训练。

## 来源与许可

17类权重来自 [obikastanya/statickd-iptc](https://huggingface.co/obikastanya/statickd-iptc)，固定版本见下载脚本；权重遵循上游CC BY-SA 4.0。IPTC定义与层级遵循CC BY 4.0。
新闻原文保留各自来源的使用条件，本仓库不再分发原文。详见 [第三方署名说明](THIRD_PARTY.md)。
