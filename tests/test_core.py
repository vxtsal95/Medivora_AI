from app import db
from app.safety import rules
from app.ingest import chunks
from app.train import metrics

def test_rules():
    assert rules('I have chest pain') and rules('I cannot breathe') and not rules('What is diabetes?')
def test_chunks():
    assert chunks('word '*200)==chunks('word '*200)
def test_metrics():
    assert metrics([0,1],[.1,.9])['recall']==1
def test_isolation(tmp_path,monkeypatch):
    import sqlite3
    def connect():
        c=sqlite3.connect(tmp_path/'test.db');c.row_factory=sqlite3.Row;return c
    monkeypatch.setattr(db,'connect',connect);db.init();a=db.create({'age':20});b=db.create({'age':40});assert db.get(a)['id']!=db.get(b)['id'];db.update(a,{'age':21});assert db.get(a)['version']==2 and db.get(b)['version']==1
