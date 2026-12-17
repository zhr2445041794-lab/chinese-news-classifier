"""从 IPTC 官方中文 HTML 生成可追溯的分类表，不改变现有模型。"""
import argparse
import hashlib
import html
import json
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://www.iptc.org/std/NewsCodes/treeview/mediatopic/mediatopic-zh-Hans.html"

def plain(value):
    return html.unescape(re.sub(r"<[^>]+>", "", value)).strip()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, help="已有官方HTML快照，可离线生成")
    args = parser.parse_args()
    if args.snapshot:
        content = args.snapshot.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            content = response.read()
    text = content.decode("utf-8")
    version_match = re.search(r"as of (\d{4}-\d{2}-\d{2})", text)
    if not version_match:
        raise ValueError("Missing official version date")
    topics = []
    for attrs, row in re.findall(r"<tr\b([^>]*)>(.*?)</tr>", text, re.S):
        code = re.search(r'data-tt-id="medtop:(\d+)"', attrs)
        if not code:
            continue
        parent = re.search(r'data-tt-parent-id="medtop:(\d+)"', attrs)
        cells = re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.S)
        if len(cells) != 3:
            raise ValueError(f"Unexpected row: {code.group(1)}")
        topics.append({"id": code.group(1), "uri": f"http://cv.iptc.org/newscodes/mediatopic/{code.group(1)}", "parent_id": parent.group(1) if parent else None, "name_zh": plain(cells[1]), "definition_zh": plain(cells[2]), "retired": "(retired)" in plain(cells[0])})
    assert len({topic['id'] for topic in topics}) == len(topics)
    ids = {topic['id'] for topic in topics}
    assert all(topic['parent_id'] is None or topic['parent_id'] in ids for topic in topics)
    roots = [topic for topic in topics if topic['parent_id'] is None and not topic['retired']]
    assert len(roots) == 17, f"Expected 17 top-level categories, got {len(roots)}"
    config = {"standard": "IPTC Media Topics", "official_snapshot_date": version_match.group(1), "project_schema_version": "1.0", "source": URL, "source_sha256": hashlib.sha256(content).hexdigest(), "attribution": "IPTC NewsCodes, Copyright IPTC, CC BY 4.0. Chinese labels and definitions reproduced from official tree; project routing rules are separate adaptations.", "license": "https://creativecommons.org/licenses/by/4.0/", "top_level_ids": [topic['id'] for topic in roots], "topics": topics, "project_output_schema": {"primary_topic_id": "One of the 17 top-level IDs, or null when undecided. Not yet implemented by current model.", "secondary_topic_ids": "Optional reviewed topics; not yet trained.", "geography": ["domestic", "international", "cross_border", "unspecified"], "status": ["classified", "needs_review", "insufficient_information", "unsupported"]}, "model_status": "Current TNEWS model has 15 old labels; it does NOT implement this standard."}
    target = ROOT / "config"
    target.mkdir(exist_ok=True)
    (target / "taxonomy.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Official snapshot:", config['official_snapshot_date'])
    print("Total rows:", len(topics), "; active:", sum(not t['retired'] for t in topics))
    for topic in sorted(roots, key=lambda t: t['id']):
        print(topic['id'], topic['name_zh'])

if __name__ == "__main__":
    main()
