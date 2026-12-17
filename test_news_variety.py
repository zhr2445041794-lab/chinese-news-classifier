"""用固定真实新闻转述样本检查网页；参考类别为AI判断，非正式测试集。"""
import argparse
import hashlib
import json
from collections import Counter
from urllib.request import ProxyHandler, Request, build_opener

from iptc_model import ROOT

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    source = ROOT / 'config' / 'news_smoke_cases.json'
    fixture = json.loads(source.read_text(encoding='utf-8'))
    taxonomy = json.loads((ROOT / 'config' / 'taxonomy.json').read_text(encoding='utf-8'))
    names = {r['id']: r['name_zh'] for r in taxonomy['topics']}
    assert set(c['expected'] for c in fixture['cases']) == set(taxonomy['top_level_ids'])
    client = build_opener(ProxyHandler({}))
    base = f'http://127.0.0.1:{args.port}'
    with client.open(base+'/api/info', timeout=10) as response:
        assert json.load(response)['app_version'] == '2.0'
    results = []
    for case in fixture['cases']:
        record = {**case, 'reference_author': 'AI assistant before inference', 'reference_is_human_gold': False}
        for mode, body in [('title', ''), ('summary', case['summary'])]:
            request = Request(base+'/api/predict', data=json.dumps({'model': 'statickd', 'text': case['title'], 'body': body}, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
            with client.open(request, timeout=20) as response:
                prediction = json.load(response)
            record[mode+'_prediction'] = prediction['label_id']
            record[mode+'_top3'] = prediction['top3']
            record[mode+'_matches_AI_reference'] = prediction['label_id']==case['expected']
        results.append(record)
    title_hits = sum(r['title_matches_AI_reference'] for r in results)
    summary_hits = sum(r['summary_matches_AI_reference'] for r in results)
    critical = {'11000000','16000000','17000000','12000000','07000000'}
    critical_hits = sum(r['summary_matches_AI_reference'] for r in results if r['expected'] in critical)
    gate = summary_hits>=16 and critical_hits>=4
    output = {'fixture_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'protocol': fixture['protocol'], 'case_count': len(results), 'reference_topics': len({r['expected'] for r in results}), 'title_matches_AI_reference': title_hits, 'summary_matches_AI_reference': summary_hits, 'critical_5_matches_AI_reference': critical_hits, 'engineering_demo_gate_passed': gate, 'gate_definition': fixture['next_step_gate'], 'formal_accuracy': None, 'same_news_or_paraphrases_in_upstream_pretraining': 'unknown', 'results': results}
    (ROOT / 'reports' / 'news_variety_results.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 20条多主题真实新闻转述：网页实测', '', fixture['protocol'], '', '本轮输入为AI根据新闻来源改写的标题与中文摘要，不是原文全文。预测前固定参考主类别；没有根据预测修改标签或删除失败样本。', '', f'仅标题：{title_hits}/20与AI参考类别一致；标题加摘要：{summary_hits}/20一致。', f'政治、战争和平、天气、宗教、卫生五类：{critical_hits}/5一致。', f'预设演示门槛：{"通过" if gate else "未通过"}。此门槛仅决定是否继续整理演示，不能证明产品级质量。', '', '| 新闻 | AI参考类别 | 仅标题预测 | 标题+摘要预测 | 摘要模式一致 |', '|---|---|---|---|---|']
    for r in results:
        lines.append(f"| [{r['title']}]({r['url']}) | {names[r['expected']]} | {names[r['title_prediction']]} | {names[r['summary_prediction']]} | {'是' if r['summary_matches_AI_reference'] else '否'} |")
    lines += ['', '## 限制', '', '- 20条为按主题挑选的方便样本，多数类别仅1条，不是随机抽样或逐类可靠评估。', '- 新闻摘要由同一AI编写并标注，可能让主题更明显，存在共同偏差；不能把一致率当成独立人工准确率。', '- 停火等新闻存在政治/战争和平边界，本轮坚持预先固定的主类别。', '- 短摘要也可能低于上游建议的正文长度，完整原文表现仍需单独评估。', '- 未独立排除上游模型见过相同新闻或同一事件的可能。', '- 本轮仅测试，不训练、不调参、不设置信心阈值。', '- 参考标签、源链接、固定样本文件哈希和全部结果均保留。', '']
    (ROOT / 'reports' / 'news_variety_results.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k!='results'}, ensure_ascii=True, indent=2))
    print('MISMATCHES:', json.dumps([{'id':r['id'],'expected':names[r['expected']],'predicted':names[r['summary_prediction']],'title':r['title']} for r in results if not r['summary_matches_AI_reference']],ensure_ascii=True))

if __name__ == '__main__':
    main()
