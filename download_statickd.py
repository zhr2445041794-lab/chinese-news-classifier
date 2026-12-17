"""下载固定版本的预训练模型；不执行上游仓库代码。"""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REPOSITORY = 'obikastanya/statickd-iptc'
REVISION = 'b9b1ed572ff67995a43e2fd496e00f63f764156e'

def main():
    target = ROOT / 'models' / 'statickd'
    target.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ('config.json', 'tokenizer.json', 'model.safetensors', 'README.md'):
        path = target / name
        if not path.exists():
            url = f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}'
            temporary = target / (name + '.part')
            with urlopen(url, timeout=90) as response, temporary.open('wb') as stream:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 80_000_000:
                        raise ValueError('Pilot download exceeds per-file limit')
                    stream.write(chunk)
            temporary.replace(path)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(name, path.stat().st_size, flush=True)
    (target / 'provenance.json').write_text(json.dumps({'repository': REPOSITORY, 'revision': REVISION, 'sha256': hashes, 'license': 'CC BY-SA 4.0 (model weights); see upstream model card', 'trained_by_this_project': False}, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
