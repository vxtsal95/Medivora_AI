import csv,json,re
from pathlib import Path
from jiwer import wer,cer
from app.voice_stt import transcribe
ROOT=Path(__file__).resolve().parents[1]
def norm(s): return ' '.join(re.findall(r'\w+',s.lower()))
def main():
    rows=list(csv.DictReader((ROOT/'data/voice_recordings.csv').open(encoding='utf-8-sig')))
    if not 10<=len(rows)<=15: raise ValueError('Provide 10–15 recordings')
    results=[]
    for row in rows:
        path=ROOT/'recordings'/row['filename']
        if not path.is_file(): raise FileNotFoundError(path)
        r=transcribe(path); ref=norm(row['reference']); hyp=norm(r['transcript'])
        terms=[t.strip() for t in row['medical_terms'].split(';') if t.strip()]
        results.append({**row,**r,'wer':wer(ref,hyp),'cer':cer(ref,hyp),'missing_terms':[t for t in terms if not re.search(r'\b'+re.escape(norm(t))+r'\b',hyp)]})
    refs=[norm(r['reference']) for r in results]; hyps=[norm(r['transcript']) for r in results]
    report={'engine':'Faster-Whisper CPU INT8','n':len(results),'wer':wer(refs,hyps),'cer':cer(refs,hyps),'exact_matches':sum(a==b for a,b in zip(refs,hyps)),'samples':results,'limitation':'Review missing terms, substitutions and potential safety impact manually.'}
    out=ROOT/'results/voice.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__': main()
