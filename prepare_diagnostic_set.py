"""记录基于标题/导语的AI主题建议，建立诊断草稿，不冒充人工测试金标准。"""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DECISIONS = {
    55445: (None, '核废水泄漏同时涉及事故和污染，需确认主事件标注规则'),
    56364: (None, '月度气温纪录与气候变暖，天气和环境边界待复核'),
    56476: ('08000000', '动物走失在街头奔跑的趣闻，不因动物字样归环境'),
    56492: (None, '垃圾收费政策延期，政治和环境边界待复核'),
    57058: ('11000000', '副总统候选人的政治经历和对华立场'),
    57274: (None, '外交共识涉及环境监测与贸易，主主题待复核'),
    57277: (None, '城市开发、环境影响和司法审查交叉'),
    57327: ('07000000', '传染病风险访谈'),
    59089: (None, '动物学家讣告兼述科研与环境保护经历，主主题待复核'),
    58654: ('07000000', '围绕人物疾病诊断的健康报道'),
    59122: ('07000000', '基本药物清单及公共卫生服务'),
    59125: ('07000000', '临床研究结果报道，仅做主题分类，不核实医疗结论'),
    59281: ('07000000', '围绕癌症担忧与健康审计的报道'),
    56422: ('07000000', '食品卫生检查'),
    56513: ('03000000', '山体滑坡伤亡和疏散，不能因提及疫情直接归卫生'),
    57052: (None, '刑事案件与后续骚乱、政治煽动交叉，不直接按宗教分类'),
    57053: (None, '艺术表演和宗教争议交叉，需要统一核心事件规则'),
    57200: ('01000000', '报纸停止印刷，核心是媒体运营事件'),
    57213: (None, '表演团体、信仰及劳动待遇争议，主主题待复核'),
    58176: (None, '宗教领袖讣告，宗教与人性主题的优先规则待确认'),
    58266: ('12000000', '天主教会新教宗选举及宗教领导职位'),
    58631: ('05000000', '学校纪律和学生权益争议'),
    58639: (None, '学者讣告同时涉及语言遗产及技术工作，主主题待复核'),
}

def main():
    source = ROOT / 'data' / 'wikinews_pilot' / 'cleaned_recent.jsonl'
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
    result = []
    for row in rows:
        topic, reason = DECISIONS.get(row['page_id'], (None, '未检查样本，待审核'))
        result.append({**row, 'suggested_primary_topic_id': topic, 'suggestion_reason': reason, 'reviewer': 'AI assistant', 'review_scope': 'title_and_lead_only', 'body_quality_review': 'heuristic_checks_passed_not_full_manual_review', 'review_status': 'ai_suggestion_pending_human_review' if topic else 'ambiguous_pending_review', 'gold_label': None, 'eligible_for_training': False, 'eligible_for_final_accuracy_report': False, 'purpose': 'development_diagnostics_only_not_final_test'})
    target = ROOT / 'data' / 'diagnostics'
    target.mkdir(exist_ok=True)
    with (target / 'iptc_diagnostic_draft.jsonl').open('w', encoding='utf-8') as stream:
        for row in result:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    counts = Counter(r['suggested_primary_topic_id'] for r in result if r['suggested_primary_topic_id'])
    summary = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'cleaned_rows': len(rows), 'title_and_lead_AI_inspected': sum(r['page_id'] in DECISIONS for r in rows), 'provisional_AI_labels': sum(counts.values()), 'ambiguous_or_unreviewed': len(rows)-sum(counts.values()), 'AI_label_counts': dict(counts), 'human_reviewed': 0, 'gold_labels': 0, 'approved_for_final_accuracy': 0, 'training_eligible': 0}
    (ROOT / 'reports' / 'diagnostic_set_status.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True, indent=2))

if __name__ == '__main__':
    main()
