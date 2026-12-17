"""少量获取开放许可新闻候选，类别仅作召回，不自动成为IPTC标签。"""
import json
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from train_baseline import ROOT

API = 'https://zh.wikinews.org/w/api.php'
CATEGORIES = {'环境': '06000000', '健康': '07000000', '宗教': '12000000', '天气': '17000000', '劳动': '09000000', '劳工': '09000000'}

def query(params):
    url = API + '?' + urlencode({'format': 'json', 'formatversion': 2, **params})
    with urlopen(Request(url, headers={'User-Agent': 'NewsClassificationStudentProject/0.1 (small local research pilot)'}), timeout=40) as response:
        data = json.load(response)
    if 'error' in data:
        raise ValueError(data['error'])
    return data

def main():
    target = ROOT / 'data' / 'wikinews_pilot'
    target.mkdir(parents=True, exist_ok=True)
    members = {}
    category_counts = {}
    for category, topic in CATEGORIES.items():
        data = query({'action': 'query', 'list': 'categorymembers', 'cmtitle': 'Category:' + category, 'cmlimit': 10, 'cmnamespace': 0, 'cmsort': 'timestamp', 'cmdir': 'desc'})
        (target / f'category_{topic}_{category}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        pages = data.get('query', {}).get('categorymembers', [])
        category_counts[category] = len(pages)
        for page in pages:
            members.setdefault(page['pageid'], {'candidate_topic_ids': set(), 'source_categories': []})
            members[page['pageid']]['candidate_topic_ids'].add(topic)
            members[page['pageid']]['source_categories'].append(category)
    records = []
    page_ids = list(members)
    for offset in range(0, len(page_ids), 15):
        data = query({'action': 'query', 'pageids': '|'.join(str(i) for i in page_ids[offset:offset+15]), 'prop': 'info|revisions|extracts', 'inprop': 'url', 'rvprop': 'ids|timestamp|content', 'rvslots': 'main', 'explaintext': 1, 'exlimit': 'max'})
        (target / f'pages_{offset}.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        for page in data.get('query', {}).get('pages', []):
            info = members[page['pageid']]
            rev = page.get('revisions', [{}])[0]
            revision = rev.get('revid')
            records.append({'page_id': page['pageid'], 'title': page['title'], 'url': page.get('fullurl'), 'revision_id': revision, 'permanent_url': f'https://zh.wikinews.org/w/index.php?oldid={revision}' if revision else None, 'attribution': '维基新闻 / Wikinews contributors; see linked page history', 'license': 'CC BY 4.0 (text, unless otherwise stated on page)', 'license_policy': 'https://zh.wikinews.org/wiki/Wikinews:版权信息', 'candidate_topic_ids': sorted(info['candidate_topic_ids']), 'source_categories': info['source_categories'], 'text': page.get('extract', ''), 'wikitext': rev.get('slots', {}).get('main', {}).get('content', ''), 'published_at': None, 'revision_timestamp_NOT_publication_date': rev.get('timestamp'), 'retrieved_at': datetime.now(timezone.utc).isoformat(), 'review_status': 'unreviewed', 'eligible_for_training': False})
    with (target / 'candidates.jsonl').open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    summary = {'unique_articles': len(records), 'category_sample_counts': category_counts, 'topic_candidate_counts_NOT_verified': dict(Counter(t for r in records for t in r['candidate_topic_ids'])), 'with_plain_text': sum(bool(r['text']) for r in records), 'with_wikitext': sum(bool(r['wikitext']) for r in records), 'published_dates_verified': 0, 'gold_labels': 0, 'training_eligible': 0, 'sample_policy': 'Up to10 direct category members sorted by category-addition timestamp, NOT publication date. May include old articles and ambiguous categories.'}
    (ROOT / 'reports' / 'wikinews_pilot_audit.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True, indent=2))

if __name__ == '__main__':
    main()
