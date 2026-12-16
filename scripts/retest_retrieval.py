"""Run from the Medivora project root: python -m scripts.retest_retrieval"""
import csv
import json
from pathlib import Path
from app.rag import retrieve, collection

ROOT = Path(__file__).resolve().parents[1]

def main():
    if not collection().count():
        raise RuntimeError('Empty knowledge base; run python -m app.ingest')
    with (ROOT / 'data/retrieval_labelled.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError('Empty evaluation dataset')
    details = []
    for row in rows:
        hits = retrieve(row['question'], k=5)
        ranks = {name: next((i for i, h in enumerate(hits, 1) if h.get(field) == row[column]), 0) for name, field, column in [('topic','topic','topic'), ('source','url','supporting_url'), ('passage','id','supporting_id')]}
        details.append({'id':row['id'], 'question':row['question'], 'ranks':ranks, 'retrieved':hits})
        print(row['id'], 'PASS' if ranks['source'] else 'FAIL', ranks)
    n = len(details)
    metrics = {}
    for name in ('topic','source','passage'):
        ranks = [d['ranks'][name] for d in details]
        metrics[name] = {'hit_at_1':sum(r == 1 for r in ranks)/n, 'hit_at_5':sum(r > 0 for r in ranks)/n, 'mrr':sum(1/r for r in ranks if r)/n}
    report = {'n':n,'metrics':metrics,'label_limitation':'Retrospective labels; independent human review not established','details':details}
    out = ROOT / 'results/retrieval_retest.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2)); print('Saved:',out)

if __name__ == '__main__':
    main()
