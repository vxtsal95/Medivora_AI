from app.profile_context import contextualize
import pytest

BASE={'status':'educational','answer':'General evidence-based answer','citations':[{'id':'1'}]}
PROFILE={'age':45,'trestbps':120,'chol':180,'conditions':'PRIVATE','medications':'SECRET','token':'TOKEN'}

def test_no_consent():
    assert contextualize(BASE,PROFILE,'What is hypertension?',False)==BASE

def test_relevant_values():
    r=contextualize(BASE,PROFILE,'What is hypertension?',True)
    assert r['personalized'] and '120 mmHg' in r['answer'] and '180 mg/dL' not in r['answer']
    assert r['citations']==BASE['citations']

def test_no_private_text():
    r=contextualize(BASE,PROFILE,'What is heart disease?',True)
    assert all(x not in r['answer'] for x in ('PRIVATE','SECRET','TOKEN'))

def test_irrelevant():
    assert not contextualize(BASE,PROFILE,'What is migraine?',True)['personalized']

@pytest.mark.parametrize('status',['emergency','refused','out_of_scope'])
def test_safety(status):
    r={**BASE,'status':status}
    assert contextualize(r,PROFILE,'What is hypertension?',True)==r

def test_invalid_values():
    assert not contextualize(BASE,{'age':'bad','trestbps':float('nan')},'What is hypertension?',True)['personalized']
