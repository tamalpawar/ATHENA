# ATHENA
### Advanced Thinking & Higher Education Neural Assistant
**An academic intelligence module in the ARIA ecosystem.**

ATHENA is a local Retrieval-Augmented Generation (RAG) application that answers questions from university PDF documents and exposes the passages/pages used as evidence.

## Assignment scope
- **Part A:** Small open model (<4B), local inference, PDF question answering, page-level evidence.
- **Part B:** 25-question evaluation template, benchmark summariser and controlled comparison protocol.
- **Part C:** 25-private-university research template and transparent scoring methodology.
- **Part D:** Use the app for a live product demonstration and explain on-device AI in plain language.

## Technology
- Qwen 2.5 3B through Ollama (3B parameters)
- Sentence Transformers `all-MiniLM-L6-v2` embeddings
- ChromaDB persistent local vector store
- pypdf extraction
- Streamlit interface

## Windows 11 installation

Recommended: Python 3.11 or 3.12.

1. Install Python: https://www.python.org/downloads/
2. Install Ollama: https://ollama.com/download
3. In PowerShell, download the model:
   ```powershell
   ollama pull qwen2.5:3b
   ```
4. Extract this folder and open PowerShell inside it:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Start:
   ```powershell
   streamlit run app.py
   ```

If script activation is blocked in the current PowerShell window:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Use
1. Ensure Ollama is running.
2. Open the local Streamlit URL shown in the terminal.
3. Upload a public, text-based PDF of at least 40 pages.
4. Click **Index document**.
5. Ask questions and inspect the evidence passages and page references.

## Privacy and offline claims
PDF processing, embeddings after download, vector storage and LLM inference are designed to run locally. Initial installation and model/embedding downloads require internet. Verify operation with internet disconnected before claiming fully offline operation. Uploaded files and vectors are stored under `private_data/`; this folder is git-ignored.

## Known limitations
- Scanned PDFs are not OCR'd in this version.
- Retrieval currently returns the top five chunks without a relevance threshold; unrelated questions may retrieve weak matches. The model is instructed to abstain, but abstention must be evaluated.
- Page references point to the original PDF page index (1-based).
- Memory and GPU utilisation are not yet automatically sampled; measure them on the target laptop during evaluation.
- This is a first complete prototype, not a validated production system.

## Evaluation
1. Fill `evaluation/questions_template.csv` using the selected PDF.
2. Write expected answers and pages before running the model.
3. Record each actual answer, citation correctness, answer correctness, latency and hallucination status.
4. Measure memory on the target device using Windows Task Manager or a process monitor.
5. Change one variable only (suggestion: top-k 5 to 3), repeat the same 25 questions, and compare.
6. Use `python evaluation/benchmark.py evaluation/results.csv` to summarise completed measurements.

Never invent accuracy, latency, memory or hallucination results.

## University research
Use `research/university_scoring_template.csv` and `research/scoring_methodology.md`. Populate 25 private universities with evidence URLs and dated public data. The template intentionally contains no fabricated university metrics or rankings.

## Tests
```powershell
pytest -q
```

## AI disclosure
Disclose the AI tools used and the parts where they assisted. Be prepared to explain the code, architecture, limitations and every reported result during the live interview.

## Submission status
See `05_Docs_and_Demo/SUBMISSION_STATUS.md` (v3) for what is measured, what is unverified, and what still needs to be run on the target laptop.

## Table-aware engine (v4) and the Visiting-faculty fix
- `athena/engine.py` is the V1 baseline and is unchanged.
- `athena/engine_tableaware.py` adds table facts. It uses a separate store (`private_data/tableaware/`), so it never touches the V1 index.
- Choose the engine with the environment variable `ATHENA_ENGINE=tableaware` (default: V1). Re-index the PDF after switching.
- Tests: `pytest -q` (11 tests, including the regression test for the Visiting Assistant Professor question).
- Deterministic comparison of V1 and v4 context: `python evaluation/compare_v1_v4_table.py`.
See `05_Docs_and_Demo/TABLE_FIX_REPORT.md` for measured and unmeasured results.
