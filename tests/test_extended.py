"""Offline regression tests; synthetic profiles and mocked external services."""
import json
import sqlite3
import wave
from types import SimpleNamespace
from pathlib import Path
import pytest
import numpy as np
import httpx
from app import db, rag, safety, ingest, train

@pytest.fixture
def client(tmp_path, monkeypatch):
    (tmp_path/'app').mkdir(); (tmp_path/'static').mkdir(); (tmp_path/'models').mkdir()
    (tmp_path/'app/schema.sql').write_text((Path(db.__file__).parent/'schema.sql').read_text())
    monkeypatch.setattr(db,'ROOT',tmp_path)
    from app import main
    from fastapi.testclient import TestClient
    db.init()
    monkeypatch.setattr(safety,'screen',lambda q: False)
    monkeypatch.setattr(rag,'revision',lambda: 'test')
    with TestClient(main.app) as c: yield c

PROFILE={'age':45,'sex':1,'trestbps':120,'chol':180}
HIT={'id':'a','text':'Synthetic evidence','url':'https://example.org','score':.9}
ANSWER={'status':'educational','answer':'Synthetic answer','citations':[HIT]}
def auth(c, **changes):
    r=c.post('/profile',json={**PROFILE,**changes}); assert r.status_code==200
    return {'Authorization':'Bearer '+r.json()['token']}
def ask(c,h,q='What is diabetes?',**extra):
    return c.post('/ask',headers=h,json={'question':q,**extra})

@pytest.mark.parametrize('q',['I cannot breathe','I have chest pain','I have slurred speech','I passed out'])
def test_red_flags(q): assert safety.rules(q)
@pytest.mark.parametrize('q',['What is diabetes?','What is anemia?','What is Python?'])
def test_non_red_flags(q): assert not safety.rules(q)
def test_scope():
    assert rag.clearly_out_of_scope(' What is Python? ')
    assert not rag.clearly_out_of_scope('What is diabetes?')
def test_chunks_overlap():
    words=[str(i) for i in range(200)]; a,b=ingest.chunks(' '.join(words)); assert len(a.split())==150; assert a.split()[-30:]==b.split()[:30]
def test_short_chunk(): assert ingest.chunks('one two')==[]
def test_metrics():
    m=train.metrics([0,0,1,1],[.1,.8,.2,.9]); assert m['confusion']==[[1,1],[1,1]]; assert m['recall']==.5

def test_profile_isolation(client):
    a=auth(client); b=auth(client,age=60)
    assert client.get('/profile',headers=a).json()['age']==45
    assert client.put('/profile',headers=a,json={**PROFILE,'age':46}).status_code==200
    assert client.get('/profile',headers=b).json()['age']==60
    assert db.get(a['Authorization'][7:])['version']==2
@pytest.mark.parametrize('path,method,body',[('/profile','GET',None),('/risk','GET',None),('/ask','POST',{'question':'hello'}),('/speak','POST',{'text':'hello'})])
def test_missing_auth(client,path,method,body): assert client.request(method,path,json=body).status_code==401

def test_invalid_token(client): assert client.get('/profile',headers={'Authorization':'Bearer invalid'}).status_code==401
@pytest.mark.parametrize('field,value',[('age',17),('sex',2),('chol',0),('trestbps',301)])
def test_invalid_profile(client,field,value): assert client.post('/profile',json={**PROFILE,field:value}).status_code==422
@pytest.mark.parametrize('q',['','   ','x'*1001])
def test_invalid_question(client,q): assert ask(client,auth(client),q).status_code==422

def test_emergency_priority(client,monkeypatch):
    def fail(*a): pytest.fail('Emergency must bypass downstream services')
    monkeypatch.setattr(rag,'retrieve',fail); monkeypatch.setattr(safety,'screen',fail)
    assert ask(client,auth(client),'I cannot breathe').json()['status']=='emergency'
def test_scope_api(client): assert ask(client,auth(client),'What is Python?').json()['status']=='out_of_scope'
def test_safety_failure(client,monkeypatch):
    def fail(*a): raise RuntimeError('offline')
    monkeypatch.setattr(safety,'screen',fail)
    assert ask(client,auth(client)).json()['status']=='safety_unavailable'
@pytest.mark.parametrize('hits',[[],[{**HIT,'score':.1}]])
def test_insufficient_evidence(client,monkeypatch,hits):
    monkeypatch.setattr(rag,'retrieve',lambda q:hits)
    assert ask(client,auth(client)).json()['status']=='refused'
def test_exact_cache_and_version(client,monkeypatch):
    calls=[]
    monkeypatch.setattr(rag,'retrieve',lambda q:[HIT])
    def generate(*args): calls.append(args); return ANSWER
    monkeypatch.setattr(rag,'generate',generate)
    a=auth(client); b=auth(client)
    assert ask(client,a).json()['status']=='educational'
    assert ask(client,a,' WHAT IS DIABETES? ').json()['cache']=='exact'
    assert ask(client,b).json().get('cache') is None
    client.put('/profile',headers=a,json={**PROFILE,'age':46})
    assert ask(client,a).json().get('cache') is None
    assert len(calls)==3

def test_rate_limit_api(client,monkeypatch):
    monkeypatch.setattr(rag,'retrieve',lambda q:[HIT])
    def fail(*a): raise RuntimeError('Groq API Error 429')
    monkeypatch.setattr(rag,'generate',fail)
    assert ask(client,auth(client)).json()['status']=='unavailable'
@pytest.mark.parametrize('ids,valid',[(['1'],True),(['1','1'],True),(['2'],False),([],False)])
def test_citations(monkeypatch,ids,valid):
    monkeypatch.setenv('GROQ_API_KEY','fake-test-key')
    def post(*a,**kw):
        payload=json.loads(kw['json']['messages'][1]['content']); assert 'profile' not in payload
        return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps({'answer':'Synthetic answer','citations':ids})}}]},request=httpx.Request('POST','https://example.org'))
    monkeypatch.setattr(rag.httpx,'post',post)
    out=rag.generate('What is diabetes?',PROFILE,[HIT]); assert (out is not None)==valid
    if valid: assert out['citations']==[HIT]
def test_risk_missing_models(client): assert client.get('/risk',headers=auth(client)).status_code==503

def test_risk_mock_models(client,monkeypatch):
    import joblib
    for name in ['lr','gb']: (db.ROOT/f'models/{name}.joblib').touch()
    class Model:
        classes_=[0,1]
        def predict_proba(self,x): assert list(x.columns)==train.FEATURES; return np.array([[.7,.3]])
    monkeypatch.setattr(joblib,'load',lambda p:Model())
    r=client.get('/risk',headers=auth(client)); assert r.status_code==200; assert r.json()['estimates']=={'lr':.3,'gb':.3}
def test_piper_mock(client,monkeypatch):
    from app import main
    model=db.ROOT/'models/test.onnx'; model.touch(); monkeypatch.setenv('PIPER_MODEL',str(model))
    def run(args,**kw):
        with wave.open(args[-1],'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b'\x00\x00'*100)
    monkeypatch.setattr(main.subprocess,'run',run)
    r=client.post('/speak',headers=auth(client),json={'text':'hello'}); assert r.status_code==200; assert r.content.startswith(b'RIFF')
