"""提取外部档案的中文评测候选，保留标签来源，不作为训练数据。"""
import csv
import hashlib
import io
import json
import re
from collections import Counter
from zipfile import ZipFile

from train_baseline import ROOT

def main():
    target = ROOT / 'data' / 'external_eval'
    with ZipFile(target / 'raw' / 'testset_manifest.zip') as archive:
        labels = list(csv.DictReader(io.TextIOWrapper(archive.open('testset_manifest/iptc_labels.csv'), encoding='utf-8-sig')))
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open('testset_manifest/test_manifest.csv'), encoding='utf-8-sig')))
    mapping = {r['label_id']: r['iptc_media_topic_id'].split(':')[-1] for r in labels}
    taxonomy = json.loads((ROOT / 'config' / 'taxonomy.json').read_text(encoding='utf-8'))
    names = {r['id']: r['name_zh'] for r in taxonomy['topics'] if r['parent_id'] is None}
    assert set(mapping.values()) == set(taxonomy['top_level_ids'])
    chinese = [r for r in rows if r['lang'] == 'zh']
    counts = Counter()
    crawl_months = Counter()
    with (target / 'zh_eval_candidates.jsonl').open('w', encoding='utf-8') as stream:
        for row in chinese:
            assert hashlib.sha1(' '.join(row['text'].split()).encode()).hexdigest() == row['text_sha1']
            topic = mapping[row['label_id']]
            counts[topic] += 1
            match = re.search(r'CC-NEWS-(\d{6})', row['warc_file'])
            if match:
                crawl_months[match.group(1)] += 1
            stream.write(json.dumps({**row, 'iptc_topic_id': topic, 'split': 'external_eval_candidate_only', 'eligible_for_training': False, 'published_at': None, 'publication_date_status': 'not provided in manifest; crawl timestamp is not publication date', 'label_status': 'upstream section mapping, not individually verified by this project'}, ensure_ascii=False) + '\n')
    summary = {'record': 'https://zenodo.org/records/24646310', 'all_languages_rows': len(rows), 'chinese_rows': len(chinese), 'covered_topics': len(counts), 'label_origins': dict(Counter(r['label_origin'] for r in chinese)), 'coverage': {t: {'name': names[t], 'rows': counts[t]} for t in sorted(taxonomy['top_level_ids'])}, 'crawl_months_NOT_publication_months': dict(sorted(crawl_months.items())), 'unique_text_hashes': len({r['text_sha1'] for r in chinese}), 'domains': dict(Counter(r['domain'] for r in chinese)), 'eligible_for_training': False, 'caveats': ['Full articles, not a headline benchmark', 'Source-section-derived labels are not per-article human gold', 'Chinese samples do not cover all 17 topics', 'Publication dates are not provided', 'Near-duplicate and event overlap with training data not yet checked', 'Text retains original publishers rights; do not redistribute as CC BY-SA text']}
    (ROOT / 'reports' / 'external_eval_audit.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ['chinese_rows', 'covered_topics', 'label_origins', 'crawl_months_NOT_publication_months']}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
