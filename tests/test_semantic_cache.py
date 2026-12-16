import sqlite3,json
import pytest
from app.semantic_cache import lookup,intent,cosine
@pytest.fixture
def db():
    c=sqlite3.connect(':memory:'); c.execute('CREATE TABLE cache(patient_id,version,revision,question,response)'); c.execute('INSERT INTO cache VALUES (?,?,?,?,?)',(1,1,'r','what is diabetes?',json.dumps({'status':'educational','answer':'Example','citations':[{'id':'a'}]}))); yield c; c.close()
def run(db,key=(1,1,'r'),q='Define diabetes',hits=None,threshold=.95,embed=lambda x:[[1.,0.] for _ in x]):
    return lookup(db,key,q,[{'id':'a'}] if hits is None else hits,embed,threshold)
def test_hit(db): assert run(db)['cache']=='semantic'
@pytest.mark.parametrize('key',[(2,1,'r'),(1,2,'r'),(1,1,'new')])
def test_isolation(db,key): assert run(db,key=key) is None
@pytest.mark.parametrize('q',['Do I have diabetes?','What are symptoms of diabetes?','Define asthma','I cannot breathe','Define not diabetes'])
def test_intent(db,q): assert run(db,q=q) is None
def test_evidence(db): assert run(db,hits=[{'id':'b'}]) is None
def test_low_similarity(db): assert run(db,embed=lambda x:[[1.,0.],[0.,1.]]) is None
def test_invalid_threshold(db): assert run(db,threshold=0) is None
def test_cosine(): assert cosine([1,0],[1,0])==1
