"""预训练 StaticKD 的本地推理适配器。实现来源及权重来源见 THIRD_PARTY.md。"""
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
EXPECTED_LABELS = [
    'arts, culture, entertainment and media', 'conflict, war and peace',
    'crime, law and justice', 'disaster, accident and emergency incident',
    'economy, business and finance', 'education', 'environment', 'health',
    'human interest', 'labour', 'lifestyle and leisure', 'politics', 'religion',
    'science and technology', 'society', 'sport', 'weather',
]
TOPIC_IDS = ['01000000', '16000000', '02000000', '03000000', '04000000', '05000000', '06000000', '07000000', '08000000', '09000000', '10000000', '11000000', '12000000', '13000000', '14000000', '15000000', '17000000']

class IPTCModel:
    def __init__(self, folder=None):
        folder = Path(folder) if folder else ROOT / 'models' / 'statickd'
        self.config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        labels = [self.config['id2label'][str(i)] for i in range(17)]
        if labels != EXPECTED_LABELS:
            raise ValueError('Unexpected model label order')
        weights = load_file(str(folder / self.config['weights']['file']))
        self.table, self.bias = weights['token_table'], weights['bias']
        if self.table.shape != (self.config['vocab_size'], 17) or self.bias.shape != (17,):
            raise ValueError('Unexpected weight shape')
        self.tokenizer = Tokenizer.from_file(str(folder / self.config['tokenizer']['file']))
        self.unknown = self.tokenizer.token_to_id(self.config['tokenizer']['unk_token'])
        taxonomy = json.loads((ROOT / 'config' / 'taxonomy.json').read_text(encoding='utf-8'))
        self.names = {r['id']: r['name_zh'] for r in taxonomy['topics']}

    def predict(self, texts):
        if not texts:
            return []
        results = []
        for encoding in self.tokenizer.encode_batch(texts, add_special_tokens=False):
            token_ids = [i for i in encoding.ids[:self.config['max_tokens']] if i != self.unknown]
            if not token_ids:
                raise ValueError('Input contains no known tokens')
            logits = np.mean(self.table[token_ids], axis=0, dtype=np.float32) + self.bias
            exp = np.exp(logits.astype(np.float64) - logits.max())
            scores = exp / exp.sum()
            ordered = np.argsort(-scores, kind='stable')[:3]
            results.append({'topic_id': TOPIC_IDS[int(ordered[0])], 'topic': self.names[TOPIC_IDS[int(ordered[0])]], 'top3': [{'topic_id': TOPIC_IDS[int(i)], 'topic': self.names[TOPIC_IDS[int(i)]], 'raw_softmax_score_NOT_calibrated': float(scores[i])} for i in ordered], 'known_tokens_used': len(token_ids)})
        return results
