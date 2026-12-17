"""本机服务冒烟检查；先启动app.py，再执行本文件，可通过--port指定端口。"""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    base = f'http://127.0.0.1:{args.port}'
    client = build_opener(ProxyHandler({}))
    with client.open(base, timeout=10) as response:
        page = response.read().decode('utf-8')
        assert 'id="body"' in page and 'value="statickd"' in page
    with client.open(base+'/api/info', timeout=10) as response:
        assert json.load(response)['app_version'] == '2.0'
    def post(payload):
        req = Request(base+'/api/predict', data=json.dumps(payload, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
        with client.open(req, timeout=20) as response:
            return json.load(response)
    headline = post({'text': '两国外长会谈讨论双边外交关系'})
    assert headline['model']=='statickd' and headline['schema']=='IPTC 17类'
    assert headline['input_mode']=='仅标题' and any('范围外' in w for w in headline['warnings'])
    full = post({'text': '两国外长会谈', 'body': '双方就外交合作和双边关系交换意见。'})
    assert full['input_mode']=='标题＋正文' and len(full['top3'])==3
    assert not any('范围外用法' in w for w in full['warnings'])
    # 检查中文正文请求大于旧版8KB限制时也能正常提交。
    long_input = post({'text': '外交会谈', 'body': '双方就外交合作交换意见。'*1000})
    assert long_input['model']=='statickd'
    for model in ('svm', 'logistic'):
        old = post({'text': '中国女排赢得比赛冠军', 'model': model})
        assert old['schema']=='TNEWS旧15类' and old['input_mode']=='仅标题'
    for invalid in ({'text':''}, {'text':'x'*501}, {'text':'标题','body':'x'*20001}, {'text':'标题','body':[]}, {'text':'标题','model':'invalid'}, {'text':'标题','model':'svm','body':'不应静默忽略'}):
        try:
            post(invalid)
        except HTTPError as error:
            assert error.code==400
        else:
            raise AssertionError('Invalid input accepted')
    print('PASS: page, version, 17-topic title/body/long-body, both legacy models, 6 invalid inputs')

if __name__ == '__main__':
    main()
