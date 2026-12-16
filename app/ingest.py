import requests, hashlib,json
from bs4 import BeautifulSoup
from app.db import ROOT,init,connect
from app.rag import collection,embed
from datetime import datetime,timezone
TOPICS=['diabetes','highbloodpressure','asthma','anemia','heartdiseases','stroke','cholesterol','obesity','pneumonia','kidneydiseases','migraine','allergy','dehydration','influenza','sleepdisorders']

def chunks(text,size=150):
    w=text.split(); return [' '.join(w[i:i+size]) for i in range(0,len(w),size-30) if len(w[i:i+size])>=20]
def main():
    init(); c=collection(); manifest=[]; seen=set()
    for topic in TOPICS:
        url=f'https://medlineplus.gov/{topic}.html'
        try:
            r=requests.get(url,timeout=25); r.raise_for_status(); s=BeautifulSoup(r.text,'html.parser'); main=s.select_one('#topic-summary') or s.select_one('main'); text=main.get_text(' ',strip=True); title=s.title.get_text(strip=True); date=s.find('meta',attrs={'name':'DC.date.modified'}); updated=date.get('content','unknown') if date else 'unknown'
            for t in chunks(text):
                id=hashlib.sha256(t.encode()).hexdigest()
                if id in seen: continue
                seen.add(id); m={'url':url,'title':title,'updated':updated,'topic':topic}; c.upsert(ids=[id],documents=[t],embeddings=embed([t]),metadatas=[m]); manifest.append({'id':id,'text':t,**m})
                with connect() as db: db.execute('INSERT OR REPLACE INTO documents VALUES (?,?,?,?)',(id,url,title,updated))
        except Exception as e: print(topic, type(e).__name__,str(e)[:150])
    if not manifest: raise RuntimeError('No documents collected; check internet')
    (ROOT/'data/manifest.json').write_text(json.dumps(manifest,indent=2)); print('Collected',len(manifest))
if __name__=='__main__': main()
