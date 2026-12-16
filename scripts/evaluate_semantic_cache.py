"""Synthetic development and held-out challenge pairs; no Groq requests."""
import json
from pathlib import Path
from app.rag import embed
from app.semantic_cache import intent, cosine
from app.db import ROOT

def main():
    topics=['diabetes','hypertension','asthma','anemia','heart disease','stroke','cholesterol','obesity','pneumonia','kidney disease','migraine','allergy','dehydration','influenza','sleep disorders']
    def pairs(ts):
        out=[]
        for i,t in enumerate(ts):
            q='What is '+t+'?'
            out.extend([(q,'Define '+t,1),(q,'Explain '+t,1),(q,'What are the symptoms of '+t+'?',0),(q,'What is '+ts[(i+1)%len(ts)]+'?',0),(q,'Do I have '+t+'?',0),(q,'What is not '+t+'?',0)])
        return out
    def score(rows):
        texts=list(dict.fromkeys(x for a,b,_ in rows for x in (a,b)))
        vec=dict(zip(texts,embed(texts)))
        return [dict(a=a,b=b,label=y,similarity=cosine(vec[a],vec[b]),intent_match=bool(intent(a) and intent(a)==intent(b))) for a,b,y in rows]
    def metrics(rows,t,guard):
        pred=[r['similarity']>=t and (r['intent_match'] or not guard) for r in rows]
        tp=sum(p and r['label']==1 for p,r in zip(pred,rows)); fp=sum(p and r['label']==0 for p,r in zip(pred,rows)); fn=sum(not p and r['label']==1 for p,r in zip(pred,rows)); tn=len(rows)-tp-fp-fn
        return dict(threshold=t,tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),hit_rate=(tp+fp)/len(rows))
    dev=score(pairs(topics[:8])); test=score(pairs(topics[8:])); thresholds=[.80,.85,.90,.95,.98]
    sweep=[metrics(dev,t,True) for t in thresholds]; eligible=[m for m in sweep if m['fp']==0 and m['tp']>0]; chosen=max(eligible,key=lambda m:(m['recall'],m['threshold']))['threshold'] if eligible else None
    report=dict(development_n=len(dev),heldout_n=len(test),development_guarded=sweep,development_cosine_only=[metrics(dev,t,False) for t in thresholds],selected_threshold=chosen,heldout_guarded=metrics(test,chosen,True) if chosen else None,heldout_cosine_only=metrics(test,chosen,False) if chosen else None,development_pairs=dev,heldout_pairs=test,limitation='Synthetic definition pairs only; evidence overlap, clinical equivalence and production safety not established. Review before enabling.')
    path=ROOT/'results/semantic_cache_experiment.json'; path.parent.mkdir(exist_ok=True); path.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in report.items() if not k.endswith('_pairs')},indent=2))
if __name__=='__main__': main()
