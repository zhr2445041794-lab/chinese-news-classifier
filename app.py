"""仅绑定本机的文本分类演示，无额外网页依赖。"""
import argparse
import json
import time
import unicodedata
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent
MODEL_FILES = {"svm": "linear_svm.joblib", "logistic": "baseline.joblib"}
LABELS = {"100": "故事", "101": "文化", "102": "娱乐", "103": "体育", "104": "财经", "106": "房产", "107": "汽车", "108": "教育", "109": "科技", "110": "军事", "112": "旅游", "113": "国际", "114": "股票", "115": "农业", "116": "游戏"}

@lru_cache(maxsize=2)
def load_model(name):
    return joblib.load(ROOT / "models" / MODEL_FILES[name])["pipeline"]

@lru_cache(maxsize=1)
def load_iptc():
    from iptc_model import IPTCModel
    return IPTCModel()

def classify(payload):
    name = payload.get("model", "statickd")
    text = payload.get("text", "")
    body = payload.get("body", "")
    if not isinstance(name, str) or name not in (*MODEL_FILES, "statickd"):
        raise ValueError("请选择有效模型")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入新闻标题")
    if len(text) > 500:
        raise ValueError("标题最多输入500个字符")
    if not isinstance(body, str) or len(body) > 20000:
        raise ValueError("正文应为文字，最多输入20000个字符")
    if name == "statickd":
        model = load_iptc()
        content = text.strip() + ('\n' + body.strip() if body.strip() else '')
        start = time.perf_counter()
        prediction = model.predict([content])[0]
        elapsed = (time.perf_counter() - start) * 1000
        warnings = ["模型仍可能强制误分类，分数未经中文独立数据校准。"]
        if not body.strip():
            warnings.insert(0, "仅标题属于上游模型的范围外用法，建议补充新闻正文。")
        elif len(body.strip()) < 200:
            warnings.insert(0, "正文较短，可能缺少判断主题所需的上下文。")
        return {"label": prediction['topic'], "label_id": prediction['topic_id'], "model": name, "schema": "IPTC 17类", "input_mode": "标题＋正文" if body.strip() else "仅标题", "prediction_ms": round(elapsed, 2), "top3": [r['topic'] for r in prediction['top3']], "warnings": warnings, "source": "obikastanya/statickd-iptc（预训练模型，本项目未训练）"}
    if body.strip():
        raise ValueError("旧15类模型只支持标题，请清空正文或选择17类模型")
    text = "".join(unicodedata.normalize("NFKC", text).split())
    if not text:
        raise ValueError("请输入有效文字")
    model = load_model(name)
    features = model.steps[0][1].transform([text])
    if features.nnz == 0:
        raise ValueError("标题中没有模型认识的特征，请尝试中文新闻标题")
    start = time.perf_counter()
    label = str(model.steps[1][1].predict(features)[0])
    elapsed = (time.perf_counter() - start) * 1000
    return {"label": LABELS[label], "label_id": label, "model": name, "schema": "TNEWS旧15类", "input_mode": "仅标题", "prediction_ms": round(elapsed, 2), "classifier_ms": round(elapsed, 2), "top3": [], "warnings": ["旧标签没有独立时政类别，也没有范围外拒识能力。"], "source": "本项目在TNEWS训练集训练的传统模型"}

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, mime="application/json; charset=utf-8"):
        body = content if isinstance(content, bytes) else json.dumps(content, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.respond(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            self.respond(200, {"app_version": "2.0", "default_model": "statickd", "body_supported": True})
        else:
            self.respond(404, {"error": "页面不存在"})

    def do_POST(self):
        if self.path != "/api/predict":
            self.respond(404, {"error": "接口不存在"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 131072:
                raise ValueError("请求内容为空或过长")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("请求格式错误")
            self.respond(200, classify(payload))
        except (ValueError, UnicodeDecodeError) as error:
            self.respond(400, {"error": str(error)})
        except FileNotFoundError:
            self.respond(503, {"error": "缺少模型文件：17类请运行download_statickd.py；旧模型请运行训练和对比脚本"})
        except ImportError:
            self.respond(503, {"error": "请先安装requirements-iptc.txt中的依赖"})
        except Exception:
            self.respond(500, {"error": "预测失败，请检查本地运行环境"})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
