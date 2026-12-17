"""记录首批AI审核意见。非人工金标准，所有建议仍需复核，不用于训练。"""
import csv
import hashlib
import json
from collections import Counter

from train_baseline import ROOT

# index -> 建议主题、理由。留空表示标题证据不足或存在明显边界问题。
DECISIONS = {
    0: ('01000000', '电影节和电影创作'),
    1: ('10000000', '家庭旅行咨询，不应由娱乐频道直接归为文娱'),
    10: ('02000000', '诈骗刑事判决'),
    11: (None, '核心为外交支持还是司法程序，需要正文'),
    20: ('03000000', '记者报道地震现场'),
    21: (None, '地震是比喻，涉及文娱人物及涉贪；需核对报道重点'),
    30: ('04000000', '项目暂停对金属行业市场的影响'),
    31: (None, '低碳经济访谈，环境/经济/政治边界需正文'),
    40: ('05000000', '艺术特长生招生考试'),
    41: ('05000000', '围绕高考的交通服务安排'),
    50: ('06000000', '影视剧组污染水源，核心事件为污染'),
    51: ('04000000', '以环保为卖点的空调降价促销，不宜视为环境治理'),
    60: (None, '治疗致死事件，医疗与法律责任需要上下文'),
    61: ('07000000', '疫苗接种及副作用'),
    70: (None, '仅题目无法确认真实新闻主题，可能为虚构故事'),
    71: (None, '情感和死亡叙事，标题不能确认事件性质'),
    80: (None, '签证政策、教育与就业多个主题，需正文'),
    81: ('09000000', '工资与劳动报酬信息'),
    90: ('10000000', '旅游目的地咨询'),
    91: ('04000000', '游戏公司版权商业协议，不是休闲玩法'),
    100: ('11000000', '政治制度立场表达'),
    101: ('11000000', '政府重新评估信息公开政策'),
    110: (None, '宗教场所爆炸不自动属于宗教新闻；事故或袭击待核实'),
    111: ('01000000', '历史建筑与文化遗产'),
    120: ('04000000', '企业会计差错更正，不是科技研发'),
    121: ('04000000', '金融产品风险咨询，不是科技研发'),
    130: ('02000000', '盗取财物并持刀伤警'),
    131: (None, '坠楼原因不明，不推断为犯罪或自杀'),
    140: ('15000000', '足球球队及教练管理'),
    141: ('15000000', '足球比赛球员表现'),
    150: ('16000000', '武装冲突中的空袭'),
    151: (None, '电子游戏攻略，不是真实军事冲突；下级游戏归属需复核'),
    160: (None, '台风是展台风云字符串的一部分，不是真实天气；赛事性质需核实'),
    161: ('05000000', '考研人数下降，降温是比喻，不是天气'),
}

def main():
    target = ROOT / 'data' / 'topic_review'
    batch = target / 'review_batch.csv'
    with batch.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    records = []
    for index, (topic, reason) in DECISIONS.items():
        row = rows[index]
        records.append({'id': row['id'], 'sentence': row['sentence'], 'candidate_topics': row['suggested_topics_NOT_GOLD'], 'suggested_primary_topic_id': topic, 'reviewer': 'AI assistant', 'status': 'ai_suggested_needs_human_review' if topic else 'insufficient_information_or_boundary_review', 'reason': reason, 'eligible_for_training': False})
    output = {'input_batch_sha256': hashlib.sha256(batch.read_bytes()).hexdigest(), 'reviewed_by_AI': len(records), 'human_reviewed': 0, 'gold_labels': 0, 'records': records}
    (target / 'ai_review_first34.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    counts = Counter(r['suggested_primary_topic_id'] for r in records if r['suggested_primary_topic_id'])
    summary = {'ai_inspected': len(records), 'ai_topic_suggestions': sum(counts.values()), 'needs_more_context_or_boundary_review': len(records)-sum(counts.values()), 'human_reviewed': 0, 'gold_labels': 0, 'training_eligible': 0, 'ai_suggestions_by_topic': dict(counts), 'method': '2 candidates from each of 17 sampled blocks; convenience audit, not random population accuracy evaluation'}
    (ROOT / 'reports' / 'first_review_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
