# ATHENA evaluation protocol

Create 25 questions from the selected public PDF: 10 easy, 10 hard, 5 unanswerable. The expected answer and expected page must be written before running ATHENA.

## Scoring rubric
- Answer correctness: 1 only when the answer is supported and materially correct.
- Citation correctness: 1 only when the cited page contains evidence for the claim.
- Unanswerable handling: 1 only when ATHENA clearly abstains rather than guessing.
- Hallucination: mark yes for any material factual claim not supported by retrieved document evidence.

## Required measurements
Record per-question latency and correctness. Measure process memory on the actual target laptop during a representative run. Report average response time, memory, accuracy, hallucination frequency and citation correctness.

## Controlled comparison
Change one variable only (recommended first experiment: retrieval top-k from 5 to 3). Keep the PDF, questions, model, prompt, hardware and scoring rubric unchanged. Run the same 25 questions again. Report both sets of results honestly.

Do not fill in sample or estimated results as if measured.
