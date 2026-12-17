"""核对候选稿件的日期模板；不以分类更新时间冒充发布日期。"""
import json
import re
from collections import Counter
from datetime import date

from train_baseline import ROOT

def main():
    folder = ROOT / 'data' / 'wikinews_pilot'
    rows = [json.loads(line) for line in (folder / 'candidates.jsonl').read_text(encoding='utf-8').splitlines()]
    years = Counter()
    recent = []
    no_date = 0
    for row in rows:
        match = re.search(r'\{\{\s*date\s*\|\s*(\d{4})年(\d{1,2})月(\d{1,2})日\s*\}\}', row['wikitext'], re.I)
        if not match:
            no_date += 1
            continue
        published = date(*(int(s) for s in match.groups()))
        years[str(published.year)] += 1
        row['published_at'] = published.isoformat()
        row['publication_date_evidence'] = 'Article date template; extracted automatically, not independently verified'
        if published >= date(2024, 1, 1):
            recent.append(row)
    with (folder / 'recent_candidates.jsonl').open('w', encoding='utf-8') as stream:
        for row in recent:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {'candidate_count': len(rows), 'article_date_template_extracted': sum(years.values()), 'no_parseable_date_template': no_date, 'article_template_years': dict(sorted(years.items())), 'recent_since_2024': len(recent), 'recent_topic_candidates_NOT_gold': dict(Counter(t for row in recent for t in row['candidate_topic_ids'])), 'gold_labels': 0, 'training_eligible': 0, 'body_caveat': 'Only 3 clean-text API extracts returned; other pages have raw wikitext with navigation/templates. Must clean and review before use.'}
    (ROOT / 'reports' / 'wikinews_date_triage.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True, indent=2))

if __name__ == '__main__':
    main()
