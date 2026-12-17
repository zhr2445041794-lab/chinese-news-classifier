# 第三方来源与署名

## StaticKD 预训练模型

来源：https://huggingface.co/obikastanya/statickd-iptc
代码/研究说明：https://github.com/obikastanya/statickd-iptc
本项目固定权重版本：`b9b1ed572ff67995a43e2fd496e00f63f764156e`。
发布者：obikastanya。权重按上游说明采用 CC BY-SA 4.0；此许可不自动适用于新闻原文。
模型权重未改动，本项目自行实现推理适配及中文主题映射，不执行下载的Python代码。
模型是上游研究者训练并发布的，本项目仅下载、适配与评测，不能声称本项目自主训练或提出StaticKD。
作者完整模型卡随权重保存于本地 `models/statickd/README.md`；文件哈希在 `provenance.json`。
代码从模型配置说明实现：分词、截断、过滤未知词元、对词元分数取均值、加偏置、softmax。
发布者将短标题列为范围外用法；本项目的仅标题实验是局限性测试。
输出分数不是经中文独立样本校准的正确概率，不能直接设阈值声称可靠拒识。

## IPTC Media Topics

官方来源：https://iptc.org/standards/media-topics/
中文定义及层级 Copyright IPTC，CC BY 4.0；快照与变更说明见 `config/taxonomy.json`。

## 新闻数据

沿用数据的各自来源条款，见 `CLASSIFICATION_STANDARD.md` 和 `reports/supplement_sources.md`。
本仓库不把上游新闻文本作为自主数据发布。
