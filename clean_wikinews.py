"""清理本地候选正文；保留原稿和清理记录，不生成训练标签。"""
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def remove_templates(text):
    output, depth, index = [], 0, 0
    while index < len(text):
        token = text[index:index+2]
        if token == '{{':
            depth += 1
            index += 2
        elif token == '}}' and depth:
            depth -= 1
            index += 2
        else:
            if depth == 0:
                output.append(text[index])
            index += 1
    return ''.join(output), bool(depth)

def clean(wikitext):
    text = re.split(r'^\s*==+\s*(?:消息來源|消息来源|新聞來源|新闻来源|相關新聞|相关新闻|Sources|參考資料|参考资料|延伸閱讀|延伸阅读|伸延閱讀|伸延阅读)\s*==+', wikitext, maxsplit=1, flags=re.M | re.I)[0]
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    # 这些模板只是内联链接/语言包装，不能与导航模板一起删掉。
    text = re.sub(r'\{\{\s*w\s*\|([^{}]+)\}\}', lambda m: m.group(1).split('|')[-1], text, flags=re.I)
    text = re.sub(r'\{\{\s*lang\s*\|[^|{}]+\|([^{}]+)\}\}', r'\1', text, flags=re.I)
    text, unbalanced = remove_templates(text)
    for tag in ('ref', 'table', 'gallery', 'style', 'script'):
        text = re.sub(rf'<{tag}\b[^>]*>.*?</{tag}>', '', text, flags=re.S | re.I)
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.S)
    # 文件说明可以包含嵌套链接，必须完整跳过外层文件链接。
    parts, index = [], 0
    while index < len(text):
        if text[index:index+2] != '[[':
            parts.append(text[index])
            index += 1
            continue
        start, depth = index, 1
        index += 2
        while index < len(text) and depth:
            pair = text[index:index+2]
            if pair == '[[':
                depth += 1
                index += 2
            elif pair == ']]':
                depth -= 1
                index += 2
            else:
                index += 1
        chunk = text[start:index]
        if not re.match(r'\[\[(?:File|Image|Category|文件|檔案|图像|圖像|分类|分類):', chunk, re.I):
            parts.append(chunk)
    text = ''.join(parts)
    # 链接目标可能带命名空间；仅保留读者看到的文字。
    text = re.sub(r'\[\[([^\[\]]+)\]\]', lambda m: m.group(1).split('|')[-1].split(':')[-1], text)
    text = re.sub(r'\[https?://\S+\s+([^\]]+)\]', r'\1', text)
    text = re.sub(r'\[https?://[^\]]+\]', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r"'{2,}", '', text)
    text = re.sub(r'^\s*=+\s*(.*?)\s*=+\s*$', r'\1', text, flags=re.M)
    text = html.unescape(text)
    lines = [re.sub(r'\s+', ' ', line).strip() for line in text.splitlines()]
    text = '\n'.join(line for line in lines if line)
    flags = []
    if unbalanced:
        flags.append('unbalanced_template')
    if len(text) < 100:
        flags.append('short_body_under_100_chars')
    if any(marker in text for marker in ('{{', '}}', '[[', ']]', '#ifeq:', 'Материалы')):
        flags.append('markup_or_navigation_residue')
    return text, flags

def main():
    folder = ROOT / 'data' / 'wikinews_pilot'
    rows = [json.loads(line) for line in (folder / 'recent_candidates.jsonl').read_text(encoding='utf-8').splitlines()]
    cleaned = []
    for row in rows:
        body, flags = clean(row['wikitext'])
        cleaned.append({k: v for k, v in row.items() if k not in ('text', 'wikitext')} | {'body': body, 'raw_wikitext_sha256': hashlib.sha256(row['wikitext'].encode()).hexdigest(), 'body_sha256': hashlib.sha256(body.encode()).hexdigest(), 'cleaning_version': '1.1', 'cleaning_flags': flags, 'eligible_for_training': False, 'review_status': 'pending_content_and_topic_review'})
    with (folder / 'cleaned_recent.jsonl').open('w', encoding='utf-8') as stream:
        for row in cleaned:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {'input_recent_candidates': len(rows), 'cleaned': len(cleaned), 'without_automatic_cleaning_flags': sum(not r['cleaning_flags'] for r in cleaned), 'flagged': [{'page_id': r['page_id'], 'flags': r['cleaning_flags']} for r in cleaned if r['cleaning_flags']], 'unique_body_hashes': len({r['body_sha256'] for r in cleaned}), 'gold_labels': 0, 'training_eligible': 0, 'limits': ['Heuristic cleaning can remove content-bearing templates', 'Manual/AI body review still required', 'No claim of near-duplicate or event-disjoint independence']}
    (ROOT / 'reports' / 'wikinews_cleaning.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True, indent=2))

if __name__ == '__main__':
    main()
