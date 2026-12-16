"""Conservative educational definition cache; never a clinical equivalence classifier."""
import re
import math
import json
import os


def intent(question):
    q = ' '.join(question.lower().strip().rstrip('?.').split())
    m = re.fullmatch(r'(?:what (?:is|are)|define|explain|give a definition of) (?:the term )?([a-z][a-z -]{1,60})', q)
    if not m:
        return None
    topic = m.group(1)
    allowed = {'diabetes','hypertension','high blood pressure','asthma','anemia','heart disease','stroke','cholesterol','obesity','pneumonia','kidney disease','migraine','allergy','dehydration','influenza','sleep disorders'}
    topic = {'high blood pressure':'hypertension'}.get(topic,topic)
    return topic if topic in allowed else None


def cosine(a,b):
    if len(a)!=len(b) or not len(a): return -1.0
    norm=math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
    return sum(x*y for x,y in zip(a,b))/norm if norm else -1.0


def lookup(conn,key,question,hits,embed,threshold):
    topic=intent(question)
    if not topic or not hits or not 0.0 < threshold <= 1.0: return None
    ids={h['id'] for h in hits}
    candidates=[]
    for old,raw in conn.execute('SELECT question,response FROM cache WHERE patient_id=? AND version=? AND revision=? LIMIT 200',key):
        if intent(old)!=topic: continue
        try:
            result=json.loads(raw)
            citations=result.get('citations',[])
            if result.get('status')!='educational' or not isinstance(result.get('answer'),str) or not result['answer'].strip() or not citations: continue
            if not all(c.get('id') in ids for c in citations): continue
            candidates.append((old,result))
        except (ValueError,TypeError,AttributeError): continue
    if not candidates: return None
    vectors=embed([question]+[q for q,_ in candidates])
    ranked=[(cosine(vectors[0],v),r) for v,(_,r) in zip(vectors[1:],candidates)]
    score,result=max(ranked,key=lambda x:x[0])
    if score>=threshold: return {**result,'cache':'semantic','cache_similarity':float(score)}
    return None
