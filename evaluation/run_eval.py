"""Run the 25 evaluation questions through ATHENA and record answers and timings.

Does NOT score correctness or hallucination. Those columns stay blank so a human
scores them against the ground truth. Run this on the target laptop with Ollama running
and the evaluation PDF already indexed in the app.

Usage (from project root, venv active):
    python evaluation/run_eval.py --questions evaluation/ATHENA_25Q_Evaluation_results.csv --top-k 5 --out evaluation/results_topk5.csv
    python evaluation/run_eval.py --questions evaluation/ATHENA_25Q_Evaluation_results.csv --top-k 3 --out evaluation/results_topk3.csv
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from athena.engine import ask, get_documents  # imported here so --help works without the models
    if not get_documents():
        raise SystemExit("No document is indexed. Start the app, upload the PDF and click Index document first.")

    rows = list(csv.DictReader(open(args.questions, encoding="utf-8-sig", newline="")))
    fields = list(rows[0].keys())
    for r in rows:
        result = ask(r["Question"], top_k=args.top_k)
        pages = sorted({s["page"] for s in result["sources"]})
        r["ATHENA_Response"] = result["answer"].replace("\n", " ")
        r["Cited_PDF_Pages"] = ",".join(str(x) for x in pages)
        r["Response_Time_ms"] = f"{result['retrieval_ms'] + result['generation_ms']:.0f}"
        r["Correct (1/0)"] = r["Citation_Relevant (1/0)"] = r["Hallucination (1/0)"] = ""  # human scoring
        print(r["Test_ID"], r["Response_Time_ms"], "ms", "pages", r["Cited_PDF_Pages"])

    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out}. Now score Correct, Citation_Relevant and Hallucination by hand.")


if __name__ == "__main__":
    main()
