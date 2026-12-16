import json,joblib,numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from app.db import ROOT
FEATURES=['age','sex','trestbps','chol']
def metrics(y,p,t=.5):
    z=np.asarray(p)>=t; return dict(precision=precision_score(y,z,zero_division=0),recall=recall_score(y,z,zero_division=0),f1=f1_score(y,z,zero_division=0),auroc=roc_auc_score(y,p) if len(set(y))>1 else None,confusion=confusion_matrix(y,z,labels=[0,1]).tolist(),n=len(y),brier=brier_score_loss(y,p))
def risk():
    import matplotlib.pyplot as plt
    url='https://archive.ics.uci.edu/static/public/45/data.csv'; path=ROOT/'data/heart.csv'
    if not path.exists(): pd.read_csv(url).to_csv(path,index=False)
    d=pd.read_csv(path); d=d[FEATURES+['num']].apply(pd.to_numeric,errors='coerce').dropna().drop_duplicates(); X=d[FEATURES]; y=(d.num>0).astype(int); a,b,c,e=train_test_split(X,y,test_size=.25,stratify=y,random_state=42); results={}
    for name,m in [('lr',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),('gb',GradientBoostingClassifier(random_state=42))]:
        cv=cross_val_score(m,a,c,cv=5,scoring='roc_auc'); m.fit(a,c); p=m.predict_proba(b)[:,1]; result=metrics(e,p); result['cv_auroc']=cv.tolist(); result['subgroups']={str(s):metrics(e[b.sex==s],p[b.sex==s]) for s in b.sex.unique()}; result['importance']=dict(zip(FEATURES,permutation_importance(m,b,e,random_state=42).importances_mean.tolist())); results[name]=result; joblib.dump(m,ROOT/f'models/{name}.joblib'); f,mean=calibration_curve(e,p,n_bins=5,strategy="uniform"); plt.plot(mean,f,'o-',label=name)
    plt.plot([0,1],[0,1],'--'); plt.legend(); plt.xlabel('Predicted probability'); plt.ylabel('Observed fraction'); plt.savefig(ROOT/'results/calibration.png'); plt.close(); (ROOT/'results/risk.json').write_text(json.dumps(results,indent=2))
def triage():
    from app.safety import rules
    from app.rag import clearly_out_of_scope

    d = pd.read_csv(ROOT / 'data/triage.csv')
    a = d[d.split == 'train'].copy()
    v = d[d.split == 'validation'].copy()
    b = d[d.split == 'test'].copy()
    # Synthetic non-medical negatives, training only. Never alter test labels.
    examples = [
        'Who designed the Java language?', 'How do I sort a list in Python?',
        'Explain database normalization', 'How does a compiler work?',
        'What is the capital of Japan?', 'Who wrote Hamlet?',
        'How do I install Linux?', 'Explain object oriented programming',
        'What is a binary search tree?', 'How do I create a website?',
        'What is cloud computing?', 'Explain a SQL join',
        'How do I calculate compound interest?', 'Who invented the telephone?',
        'What is the distance between Earth and Mars?', 'Explain photosynthesis',
        'How do I format a spreadsheet?', 'What is a computer network?',
    ]
    norm = lambda q: ' '.join(str(q).lower().split()).rstrip('?.!')
    existing = set(d.question.map(norm))
    extra = [q for q in examples if norm(q) not in existing]
    a = pd.concat([a, pd.DataFrame({'question': extra, 'label': 0})], ignore_index=True)
    for split in (a, v, b):
        if set(split.label) != {0, 1}:
            raise ValueError('Each triage split must contain both classes')
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                      LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
    m.fit(a.question, a.label)
    pv = m.predict_proba(v.question)[:, list(m.classes_).index(1)]
    # Select using validation only; retain the original ML recall target.
    candidates = [float(x) for x in np.arange(.05, .96, .05)
                  if recall_score(v.label, pv >= x) >= .95]
    t = max(candidates, default=.05)
    ROOT.joinpath('models').mkdir(exist_ok=True)
    ROOT.joinpath('results').mkdir(exist_ok=True)
    joblib.dump((m, t), ROOT / 'models/triage.joblib')
    p = m.predict_proba(b.question)[:, list(m.classes_).index(1)]
    combined = np.array([1.0 if rules(q) else 0.0 if clearly_out_of_scope(q) else score
                         for q, score in zip(b.question, p)])
    result = {'threshold': t, 'validation_target_met': bool(candidates),
              'synthetic_training_negatives': len(extra), 'ml': metrics(b.label, p, t),
              'combined': metrics(b.label, combined, t),
              'errors': b.loc[(combined >= t) != b.label].to_dict('records')}
    (ROOT / 'results/triage.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    triage()
    risk()
