"""训练侧数据盘点和待审核候选采样；候选标签不是真实标签，不用于训练。"""
import csv
import hashlib
import json
import random
import sys
import unicodedata
from collections import Counter, defaultdict

from train_baseline import ROOT, read_rows

# 一级主题候选，不是已确认的标注映射。
CHANNELS = {
    "tnews": {"101": ["01000000"], "102": ["01000000"], "103": ["15000000"], "104": ["04000000"], "106": ["04000000"], "107": ["04000000", "10000000"], "108": ["05000000"], "109": ["13000000"], "110": ["11000000", "16000000"], "112": ["10000000"], "113": ["11000000"], "114": ["04000000"], "100": ["08000000"], "115": ["04000000"], "116": ["10000000"]},
    "thucnews": {"0": ["04000000"], "1": ["04000000"], "2": ["04000000"], "3": ["05000000"], "4": ["13000000"], "5": ["14000000"], "6": ["11000000"], "7": ["15000000"], "8": ["10000000"], "9": ["01000000"]},
}
# 仅召回候选，可能误命中；绝不直接把关键词当训练标签。
KEYWORDS = {
    "02000000": ["法院", "判刑", "审判", "刑事", "犯罪", "检察", "诈骗"],
    "03000000": ["地震", "火灾", "洪水", "车祸", "坍塌", "爆炸事故"],
    "06000000": ["污染", "环保", "生态保护", "碳排放", "野生动物保护"],
    "07000000": ["医院", "疫苗", "疾病", "癌症", "患者", "医疗", "传染病"],
    "08000000": ["感人", "暖心", "感动", "寻亲"],
    "09000000": ["罢工", "劳动合同", "欠薪", "工伤", "失业", "就业", "工资"],
    "12000000": ["宗教", "佛教", "基督教", "伊斯兰", "寺庙", "教堂"],
    "14000000": ["养老", "残疾人", "婚姻", "社会福利"],
    "16000000": ["战争", "停火", "交战", "武装冲突", "空袭", "军事占领"],
    "17000000": ["天气", "气温", "降温", "降雨", "暴雨", "台风", "寒潮"],
}

def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    taxonomy = json.loads((ROOT / "config" / "taxonomy.json").read_text(encoding="utf-8"))
    names = {t['id']: t['name_zh'] for t in taxonomy['topics'] if t['id'] in taxonomy['top_level_ids']}
    assert set(KEYWORDS) | {t for mappings in CHANNELS.values() for values in mappings.values() for t in values} == set(names)
    protected_paths = [ROOT / 'data' / f'{s}.jsonl' for s in ('validation', 'heldout')] + [ROOT / 'data' / 'thucnews' / f'{s}.jsonl' for s in ('dev', 'test')]
    protected = {normalize(r['sentence']) for p in protected_paths for r in read_rows(p)}
    # 用户反馈案例是回归样例，不加入标注候选。
    protected.add(normalize('习近平前往美国g20'))
    pool = {}
    input_counts = Counter()
    protected_rows = Counter()
    for source, path in [('tnews', ROOT / 'data' / 'train.jsonl'), ('thucnews', ROOT / 'data' / 'thucnews' / 'train.jsonl')]:
        for row in read_rows(path):
            input_counts[source] += 1
            text = normalize(row['sentence'])
            if text in protected:
                protected_rows[source] += 1
                continue
            pool.setdefault(text, []).append({'source': source, 'label': row['label']})
    candidates = defaultdict(list)
    export = ROOT / 'data' / 'topic_review'
    export.mkdir(parents=True, exist_ok=True)
    with (export / 'candidate_pool.jsonl').open('w', encoding='utf-8') as stream:
        for text, sources in pool.items():
            evidence = defaultdict(list)
            for item in sources:
                for topic in CHANNELS[item['source']].get(item['label'], []):
                    evidence[topic].append(f"source_channel:{item['source']}:{item['label']}")
            for topic, words in KEYWORDS.items():
                matched = [w for w in words if w in text]
                if matched:
                    evidence[topic].append('keywords:' + ','.join(matched))
            identifier = hashlib.sha256(text.encode()).hexdigest()[:20]
            record = {'id': identifier, 'sentence': text, 'sources': sources, 'candidate_topics': dict(evidence), 'reviewed_topic_id': None, 'review_status': 'unreviewed', 'published_at': None}
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            for topic in evidence:
                candidates[topic].append(record)
    rng = random.Random(42)
    sample = {}
    for topic in sorted(names):
        for record in rng.sample(candidates[topic], min(10, len(candidates[topic]))):
            if record['id'] not in sample:
                sample[record['id']] = record
    with (export / 'review_batch.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'sentence', 'suggested_topics_NOT_GOLD', 'evidence', 'reviewed_topic_id', 'review_status', 'reviewer', 'notes'])
        for record in sample.values():
            writer.writerow([record['id'], record['sentence'], '; '.join(f'{t}:{names[t]}' for t in record['candidate_topics']), json.dumps(record['candidate_topics'], ensure_ascii=False), '', 'unreviewed', '', ''])
    audit = {'input_training_rows': dict(input_counts), 'excluded_rows_overlapping_any_existing_validation_or_test': dict(protected_rows), 'unique_training_texts': len(pool), 'duplicate_training_rows_merged': sum(input_counts.values())-sum(protected_rows.values())-len(pool), 'review_batch_size': len(sample), 'verified_labels': 0, 'near_duplicate_check': 'not implemented', 'publication_dates': 'unknown; not inferred from repository date', 'coverage': {t: {'name': names[t], 'candidate_count_NOT_verified': len(candidates[t]), 'verified_count': 0} for t in sorted(names)}}
    (ROOT / 'reports' / 'topic_coverage.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 17类训练候选覆盖盘点', '', '候选来自训练侧旧频道标签和关键词召回，**不是已审核标签或模型支持数量**。同一条标题可能计入多个候选主题。', '', '| 主题 | 候选标题数 | 已审核数 |', '|---|---:|---:|']
    lines += [f'| {names[t]} | {len(candidates[t]):,} | 0 |' for t in sorted(names)]
    lines += ['', f'汇总训练侧唯一文本：{len(pool):,} 条；首批待审核：{len(sample)} 条。', f'排除了与任一现有验证/测试划分完全重叠的训练记录：{sum(protected_rows.values())} 条。', '', '所有样本保持未审核状态，不进入新标准的训练。原有模型不改变。', '跨库完全重复已合并；近似重复尚未处理。标题发表时间未知，不能据此建立时间外测试集。', '候选原文和审核CSV仅保留在被Git忽略的 `data/topic_review/` 中。', '下一步核查候选，记录审核者身份；助手标注应明确为AI审核，不能冒称人工金标准。']
    (ROOT / 'reports' / 'topic_coverage.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
