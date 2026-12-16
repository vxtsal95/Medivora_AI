import csv
import json
from pathlib import Path
from datetime import datetime
from jiwer import wer, cer

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "voice_transcripts.csv"
OUTPUT = ROOT / "results" / "voice.json"

with INPUT.open(encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

if not rows or any(
    not row["transcript"].strip() for row in rows
):
    raise ValueError(
        "Complete all actual voice transcripts first."
    )


def normalize(text):
    return " ".join(
        "".join(
            c for c in text.lower()
            if c.isalnum() or c.isspace()
        ).split()
    )


references = []
transcripts = []
details = []

for index, row in enumerate(rows, 1):
    reference = normalize(row["reference"])
    transcript = normalize(row["transcript"])

    references.append(reference)
    transcripts.append(transcript)

    details.append({
        "id": index,
        "reference": row["reference"],
        "transcript": row["transcript"],
        "wer_percent": round(
            wer(reference, transcript) * 100, 2
        ),
        "cer_percent": round(
            cer(reference, transcript) * 100, 2
        ),
        "exact_match": reference == transcript
    })

overall_wer = wer(references, transcripts)
overall_cer = cer(references, transcripts)

exact_matches = sum(
    item["exact_match"] for item in details
)

report = {
    "evaluated_at": datetime.now().isoformat(),
    "stt_engine": "WebKit Speech Recognition",
    "total_samples": len(rows),
    "wer_percent": round(overall_wer * 100, 2),
    "cer_percent": round(overall_cer * 100, 2),
    "exact_matches": exact_matches,
    "exact_match_percent": round(
        exact_matches / len(rows) * 100, 2
    ),
    "sample_results": details
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("=" * 50)
print("MEDIVORA AI - VOICE EVALUATION")
print("=" * 50)
print("Total samples:", len(rows))
print("WER:", report["wer_percent"], "%")
print("CER:", report["cer_percent"], "%")
print("Exact matches:", exact_matches)
print("Exact match rate:",
      report["exact_match_percent"], "%")
print("Report saved:", OUTPUT)