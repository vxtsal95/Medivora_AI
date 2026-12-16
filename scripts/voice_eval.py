import csv,json,re
from pathlib import Path
from jiwer import wer
p=Path('data/voice_review.csv'); rows=list(csv.DictReader(p.open(encoding='utf-8'))); done=[r for r in rows if r['recorded'].lower()=='yes']; norm=lambda s:' '.join(re.findall(r'\w+',s.lower())); result={'n':len(done),'wer':wer([norm(r['reference']) for r in done],[norm(r['transcript']) for r in done]) if done else None,'details':done};Path('results/voice_review.json').write_text(json.dumps(result,indent=2));print(result)
