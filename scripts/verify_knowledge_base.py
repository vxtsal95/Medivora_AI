
import json
from collections import Counter
from pathlib import Path

from app.rag import collection, retrieve

ROOT = Path(__file__).resolve().parent.parent


def main():
    c = collection()

    data = c.get(
        include=["documents", "metadatas"]
    )

    ids = data["ids"]
    documents = data["documents"]
    metadata = data["metadatas"]

    topics = Counter(
        m.get("topic", "unknown") for m in metadata
    )

    sources = sorted({
        m["url"] for m in metadata if m.get("url")
    })

    missing_metadata = sum(
        not all(m.get(k) for k in
                ["url", "title", "topic", "updated"])
        for m in metadata
    )

    questions = {
        "What is diabetes?": "diabetes",
        "What is hypertension?": "highbloodpressure",
        "What is asthma?": "asthma",
        "What is anemia?": "anemia",
        "What is pneumonia?": "pneumonia"
    }

    tests = []

    for question, topic in questions.items():
        hits = retrieve(question, k=5)

        passed = any(
            h.get("topic") == topic for h in hits
        )

        tests.append({
            "question": question,
            "expected_topic": topic,
            "passed": passed
        })

    report = {
        "collection": c.name,
        "total_chunks": c.count(),
        "unique_ids": len(set(ids)),
        "duplicate_texts": (
            len(documents) - len(set(documents))
        ),
        "total_topics": len(topics),
        "topic_distribution": dict(topics),
        "total_sources": len(sources),
        "sources": sources,
        "missing_metadata": missing_metadata,
        "retrieval_tests": tests,
        "tests_passed": sum(t["passed"] for t in tests),
        "total_tests": len(tests)
    }

    output = ROOT / "results" / "knowledge_base_report.json"
    output.parent.mkdir(exist_ok=True)

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))
    print("\nReport saved:", output)


if __name__ == "__main__":
    main()
