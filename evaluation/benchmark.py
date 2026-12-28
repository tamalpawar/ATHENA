"""Summarise an ATHENA evaluation CSV.

Answerable and unanswerable results are reported separately and never combined.
Blank cells are NOT MEASURED: excluded from each denominator, and the count is reported.
Latency is reported only when at least 25 timed runs exist; otherwise it is withheld.
Memory is never computed here; it must be measured on the target laptop.

Usage:
    python evaluation/benchmark.py evaluation/ATHENA_25Q_Evaluation_reviewed.csv
"""
import csv
import json
import statistics
import sys
from pathlib import Path

COL = {
    "correct": "Correct (1/0)",
    "citation": "Citation_Relevant (1/0)",
    "latency_ms": "Response_Time_ms",
    "hallucination": "Hallucination (1/0)",
}
ANSWERABLE = {"Easy", "Hard"}
UNANSWERABLE = {"Unanswerable"}
MIN_LATENCY_N = 25


def _num(value):
    value = (value or "").strip()
    try:
        return float(value) if value else None
    except ValueError:
        return None


def _rate(rows, column, categories):
    vals = [_num(r[column]) for r in rows if r["Category"] in categories]
    vals = [v for v in vals if v is not None]
    return {"value": round(sum(vals) / len(vals), 4) if vals else None, "n": len(vals)}


def summarise(rows):
    lat = [_num(r[COL["latency_ms"]]) for r in rows]
    lat = [v for v in lat if v is not None]
    enough = len(lat) >= MIN_LATENCY_N
    return {
        "questions_total": len(rows),
        "answerable_accuracy": _rate(rows, COL["correct"], ANSWERABLE),
        "answerable_accuracy_easy": _rate(rows, COL["correct"], {"Easy"}),
        "answerable_accuracy_hard": _rate(rows, COL["correct"], {"Hard"}),
        "unanswerable_refusal_accuracy": _rate(rows, COL["correct"], UNANSWERABLE),
        "citation_relevance_answerable": _rate(rows, COL["citation"], ANSWERABLE),
        "hallucination_answerable": _rate(rows, COL["hallucination"], ANSWERABLE),
        "hallucination_unanswerable": _rate(rows, COL["hallucination"], UNANSWERABLE),
        "latency_ms": {
            "n": len(lat),
            "mean": round(statistics.mean(lat), 1) if enough else None,
            "median": round(statistics.median(lat), 1) if enough else None,
            "note": "Withheld: fewer than 25 timed runs" if not enough else "",
        },
        "memory_mb": {"value": None, "note": "NOT MEASURED - record on target laptop"},
    }


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "evaluation/ATHENA_25Q_Evaluation_reviewed.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
    if not rows:
        raise SystemExit("No evaluation rows found.")
    result = summarise(rows)
    out = path.with_name("metrics.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
