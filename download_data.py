"""下载官方 TNEWS 数据；原始数据不提交 GitHub。"""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
URL = "https://storage.googleapis.com/cluebenchmark/tasks/tnews_public.zip"

def main():
    target = ROOT / "data" / "raw"
    target.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=120) as response:
        content = response.read()
    with ZipFile(io.BytesIO(content)) as archive:
        for name in ("train.json", "dev.json", "labels.json"):
            matches = [item for item in archive.namelist() if Path(item).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name}, found {matches}")
            (target / name).write_bytes(archive.read(matches[0]))
    metadata = {"url": URL, "archive_sha256": hashlib.sha256(content).hexdigest()}
    (target / "source.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Downloaded train.json, dev.json, labels.json")

if __name__ == "__main__":
    main()
