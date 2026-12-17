"""下载独立评测候选档案。绝不并入训练集；原文仍保留在本地。"""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RECORD = '24646310'

def fetch(url):
    with urlopen(Request(url, headers={'User-Agent': 'NewsClassificationStudentProject/0.1'}), timeout=90) as response:
        return response.read()

def main():
    target = ROOT / 'data' / 'external_eval' / 'raw'
    target.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(fetch(f'https://zenodo.org/api/records/{RECORD}'))
    (target / 'record.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    for file in metadata['files']:
        if file['key'] not in ('testset_manifest.zip', 'README.md'):
            continue
        if file['size'] > 25_000_000:
            raise ValueError('Pilot file exceeds 25MB limit')
        path = target / file['key']
        content = path.read_bytes() if path.exists() else fetch(file['links']['self'])
        algorithm, expected = file['checksum'].split(':', 1)
        if hashlib.new(algorithm, content).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {file["key"]}')
        path.write_bytes(content)
        print(file['key'], len(content), hashlib.sha256(content).hexdigest())
    with ZipFile(target / 'testset_manifest.zip') as archive:
        for info in archive.infolist():
            print(info.filename, info.file_size)

if __name__ == '__main__':
    main()
