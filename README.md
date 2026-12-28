
# ATHENA
### Advanced Thinking & Higher Education Neural Assistant

ATHENA is a local AI-powered academic intelligence assistant that uses Retrieval-Augmented Generation (RAG) to answer questions from PDF documents with relevant passages and page-level citations.

## Project Overview

ATHENA combines a lightweight open-source language model, semantic search, and document retrieval to provide evidence-based answers from user-provided documents.

The application is designed to run locally, keeping document processing, vector storage, and language model inference on the user's machine.

## Core Features

- **PDF Question Answering:** Ask questions about uploaded PDF documents.
- **Retrieval-Augmented Generation:** Retrieve relevant document passages before generating answers.
- **Page-Level Citations:** Display source pages and evidence passages.
- **Local AI Inference:** Run a language model locally without paid AI APIs.
- **Persistent Storage:** Store document embeddings locally for subsequent queries.
- **Interactive Interface:** Use a Streamlit-based interface to upload documents and interact with the assistant.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Language Model | Qwen 2.5 3B |
| Local Inference | Ollama |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| PDF Processing | pypdf |
| User Interface | Streamlit |

## System Requirements

- Windows 10/11
- Python 3.11 or 3.12
- Ollama
- Minimum 8 GB RAM recommended
- Internet connection for initial model and dependency downloads

## Installation

**1. Install the prerequisites**

- Python: https://www.python.org/downloads/
- Ollama: https://ollama.com/download

**2. Download the language model**

```powershell
ollama pull qwen2.5:3b
```

**3. Create and activate a virtual environment**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**5. Run ATHENA**

```powershell
streamlit run app.py
```

## Usage

1. Ensure Ollama is running.
2. Launch ATHENA using Streamlit.
3. Upload a text-based PDF document of at least 40 pages.
4. Select **Index Document**.
5. Ask questions about the uploaded document.
6. Review the generated response and supporting evidence passages.

## Evaluation

ATHENA's evaluation framework covers:

- Answer accuracy
- Average response time
- Memory usage
- Hallucination frequency
- Citation correctness

The evaluation process uses 25 test questions:
- 10 easy questions
- 10 hard questions
- 5 unanswerable questions

A controlled experiment changes one variable at a time to compare system performance. Measurements must be recorded from actual runs; no estimated or fabricated results are reported.

## Limitations

- Scanned PDFs are not supported through OCR.
- Retrieval can return weakly relevant passages for unrelated questions.
- The model may generate incorrect answers; citations must be independently checked.
- Memory and GPU utilisation require external measurement.
- Initial model and embedding downloads require an internet connection.

## Testing

Run the test suite using:

```powershell
pytest -q
```

## AI Disclosure

AI-assisted development tools were used during implementation. The project architecture, code, evaluation methodology, limitations, and reported results should be understood and explainable by the project developer.

---

**ATHENA — Advanced Thinking & Higher Education Neural Assistant**

*Local AI. Document Intelligence. Evidence-Based Answers.*
