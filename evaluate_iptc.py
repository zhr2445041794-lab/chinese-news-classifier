"""固定预训练模型的诊断实验；所有分数说明参考标签的局限。"""
import json
import sys
import time
from collections import Counter

from sklearn.metrics import accuracy_score, f1_score

from iptc_model import IPTCModel, ROOT

def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    start = time.perf_counter()
    model = IPTCModel()
    load_seconds = time.perf_counter() - start
    draft = read(ROOT / 'data' / 'diagnostics' / 'iptc_diagnostic_draft.jsonl')
    start = time.perf_counter()
    title_predictions = model.predict([r['title'] for r in draft])
    body_predictions = model.predict([r['title']+'\n'+r['body'] for r in draft])
    diagnostic_seconds = time.perf_counter() - start
    labeled = [i for i,r in enumerate(draft) if r['suggested_primary_topic_id']]
    agreement = {}
    for name, predictions in [('title_only', title_predictions), ('title_and_body', body_predictions)]:
        agreement[name] = {'agreed_with_provisional_AI_label': sum(predictions[i]['topic_id'] == draft[i]['suggested_primary_topic_id'] for i in labeled), 'AI_labeled_reference_count': len(labeled), 'NOT_gold_accuracy': True}
    private = ROOT / 'data' / 'diagnostics'
    with (private / 'iptc_predictions.jsonl').open('w', encoding='utf-8') as stream:
        for row, title, body in zip(draft, title_predictions, body_predictions):
            stream.write(json.dumps({'page_id': row['page_id'], 'title': row['title'], 'AI_suggested_topic': row['suggested_primary_topic_id'], 'title_prediction': title, 'title_and_body_prediction': body, 'reference_is_human_gold': False}, ensure_ascii=False)+'\n')
    external = read(ROOT / 'data' / 'external_eval' / 'zh_eval_candidates.jsonl')
    start = time.perf_counter()
    external_predictions = model.predict([r['text'] for r in external])
    external_seconds = time.perf_counter() - start
    truth = [r['iptc_topic_id'] for r in external]
    predicted = [r['topic_id'] for r in external_predictions]
    observed = sorted(set(truth))
    f1 = f1_score(truth, predicted, labels=observed, average='macro', zero_division=0)
    with (ROOT / 'data' / 'external_eval' / 'statickd_predictions.jsonl').open('w', encoding='utf-8') as stream:
        for row, pred in zip(external, external_predictions):
            stream.write(json.dumps({'doc_id': row['doc_id'], 'source_reference_topic': row['iptc_topic_id'], 'prediction': pred}, ensure_ascii=False)+'\n')
    probe = '习近平前往美国g20'
    regression = model.predict([probe])[0]
    # 批量与逐条推理必须一致；空字符串不能被悄悄分类。
    assert model.predict([draft[0]['title']])[0]['topic_id'] == title_predictions[0]['topic_id']
    try:
        model.predict([''])
    except ValueError:
        pass
    else:
        raise AssertionError('Empty input was not rejected')
    summary = {'model': 'obikastanya/statickd-iptc', 'revision': 'b9b1ed572ff67995a43e2fd496e00f63f764156e', 'trained_by_project': False, 'model_load_seconds': load_seconds, 'diagnostics': {'rows': len(draft), 'agreement_with_AI_suggestions_ONLY': agreement, 'prediction_changed_with_body': sum(a['topic_id']!=b['topic_id'] for a,b in zip(title_predictions,body_predictions)), 'seconds_for_both_modes': diagnostic_seconds}, 'external': {'rows': len(external), 'reference_type': 'publisher section mapping, NOT human gold', 'reference_categories_present': len(observed), 'agreement_with_publisher_labels': accuracy_score(truth,predicted), 'macro_f1_against_publisher_labels_over_7_reference_categories': f1, 'predicted_other_than_7_reference_categories': sum(p not in observed for p in predicted), 'inference_seconds': external_seconds, 'class_counts': dict(Counter(truth)), 'per_category_agreement': {t: sum(p==y for p,y in zip(predicted,truth) if y==t)/truth.count(t) for t in observed}}, 'user_regression': {'text': probe, 'prediction': regression, 'scope': 'single out-of-scope short headline; NOT accuracy evidence'}, 'limitations': ['Headline input is outside upstream intended use', '12 provisional diagnostic labels were AI-suggested using title/lead only', 'External section labels can be wrong and cover only 7 themes', 'No independent Chinese calibration or reliable rejection threshold', 'No training or hyperparameter selection performed in this experiment']}
    (ROOT / 'reports' / 'iptc_experiment.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
