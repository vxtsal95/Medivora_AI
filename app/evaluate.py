import csv,json
from app.db import ROOT
from app.rag import retrieve
from jiwer import wer

def main():
    rows=list(csv.DictReader((ROOT/'data/retrieval_questions.csv').open())); results=[]
    for r in rows:
        hits=retrieve(r['question']); rank=next((i+1 for i,h in enumerate(hits) if h['topic']==r['topic']),0); results.append({**r,'rank':rank,'retrieved':hits})
    out={'n':len(rows),'topic_hit_at_5':sum(bool(r['rank']) for r in results)/len(rows),'mrr':sum(1/r['rank'] if r['rank'] else 0 for r in results)/len(rows),'details':results}; (ROOT/'results/retrieval.json').write_text(json.dumps(out,indent=2))
    p=ROOT/'data/voice_transcripts.csv'
    if p.exists():
        v=list(csv.DictReader(p.open())); v=[r for r in v if r['transcript'].strip()];
        if v: (ROOT/'results/voice.json').write_text(json.dumps({'n':len(v),'wer':wer([r['reference'] for r in v],[r['transcript'] for r in v]),'details':v},indent=2))
if __name__=='__main__':main()
