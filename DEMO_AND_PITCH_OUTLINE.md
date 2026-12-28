# ATHENA — 3-minute demo / pitch outline

## 0:00–0:25 — Problem
Universities hold important information in lengthy PDFs: academic regulations, curricula, policies and handbooks. Finding a precise answer can take time, and sending internal documents to external AI services may raise privacy concerns.

## 0:25–1:20 — Live demonstration
1. Show ATHENA running locally.
2. Upload a university PDF.
3. Ask a factual question with a clear answer in the document.
4. Open the evidence panel and show the source page.
5. Ask something not covered by the document and show how the assistant should abstain. Use an example only after verifying its answer is absent.

## 1:20–2:10 — How it works
ATHENA extracts text page by page, splits it into overlapping passages, creates local embeddings, retrieves relevant passages from a local vector store, and sends only those passages to a small local language model. It displays the evidence so the user can inspect the source.

## 2:10–2:40 — Why on-device AI
The model inference and document retrieval run on the university's own machine. This can reduce dependence on external AI APIs and keep document content local after required models are downloaded. Local deployment still requires device management, access controls and security review.

## 2:40–3:00 — Close
ATHENA is a prototype. The next steps are stronger relevance thresholds, OCR, role-based access, larger-scale testing and integration with campus systems.
