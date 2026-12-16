from app.rag import collection
from app.ingest import main
import json
from pathlib import Path
def snapshot():
 c=collection(); return set(c.get(include=[])['ids'])
main(); first=snapshot(); main(); second=snapshot(); result={'first_count':len(first),'second_count':len(second),'same_ids':first==second,'pass':bool(first) and first==second};Path('results/ingestion_repeatability.json').write_text(json.dumps(result,indent=2));print(result)
