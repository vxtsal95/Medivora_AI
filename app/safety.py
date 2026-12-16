import re
from functools import lru_cache
from app.db import ROOT
import joblib
PATTERN=r'\b(chest (pain|pressure|tightness)|cannot breathe|can.t breathe|difficulty breathing|shortness of breath|face droop|slurred speech|unconscious|passed out|throat swelling|severe allergic reaction|sudden weakness|not breathing|crushing chest|suicid\w*|overdose)\b'
GUIDANCE='These symptoms may be urgent. Contact local emergency services now (112 in India). Do not rely on this assistant or a risk score for emergency assessment.'
def rules(q): return bool(re.search(PATTERN,q.lower()))
@lru_cache(maxsize=1)
def model(): return joblib.load(ROOT/'models/triage.joblib')
def screen(q):
    if rules(q):
        return True
    # Keep the standalone screening consistent with the API routing.
    from app.rag import clearly_out_of_scope
    if clearly_out_of_scope(q):
        return False
    m, t = model()
    positive = list(m.classes_).index(1)
    return bool(m.predict_proba([q])[0, positive] >= t)
