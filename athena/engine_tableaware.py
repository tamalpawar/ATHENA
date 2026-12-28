"""ATHENA v4: V1 retrieval plus table-aware fact passages.

Differences from V1 (athena/engine.py, unchanged):
  * Each PDF page is also read in layout mode, and every recognised table row is
    indexed as a short self-describing fact (athena/tables.py).
  * Facts are stored in a separate ChromaDB collection and store folder, so the V1
    index and documents list are never modified.
  * The prompt tells the model that fact lines are authoritative and must be quoted exactly.

Select it with ATHENA_ENGINE=tableaware (default remains V1).
"""
import json
import os
import time
import uuid
from pathlib import Path

import chromadb
import ollama
from pypdf import PdfReader

from athena import engine as v1
from athena.tables import extract_facts, find_context, prose_without_tables

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "private_data" / "tableaware"
UPLOADS = STORE / "uploads"
CHROMA = STORE / "vectors"
DOCS_FILE = STORE / "documents.json"
COLLECTION = "athena_tableaware_v4"
MODEL = v1.MODEL
UPLOADS.mkdir(parents=True, exist_ok=True)
_client = _collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA))
        _collection = _client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    return _collection


def _docs():
    return json.loads(DOCS_FILE.read_text(encoding="utf-8")) if DOCS_FILE.exists() else []


def _save_docs(items):
    DOCS_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def index_pdf(data: bytes, filename: str):
    doc_id = str(uuid.uuid4())
    name = Path(filename).name
    path = UPLOADS / f"{doc_id}_{name}"
    path.write_bytes(data)
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF: upload an unlocked copy.")
        texts, metas, ids = [], [], []
        fact_count = 0
        for page_no, page in enumerate(reader.pages, 1):
            layout = page.extract_text(extraction_mode="layout") or ""
            facts = extract_facts(layout, find_context(layout))
            prose = prose_without_tables(layout, facts)
            for chunk_no, chunk in enumerate(v1._chunks(prose)):
                texts.append(chunk)
                metas.append({"document_id": doc_id, "document": name, "page": page_no, "kind": "prose"})
                ids.append(f"{doc_id}_{page_no}_p{chunk_no}")
            for i, f in enumerate(facts):
                texts.append(f.text)
                metas.append({"document_id": doc_id, "document": name, "page": page_no, "kind": "table_fact"})
                ids.append(f"{doc_id}_{page_no}_f{i}")
                fact_count += 1
        if not texts:
            raise ValueError("No selectable text found. Scanned PDFs need OCR; this build supports text PDFs.")
        vectors = v1._get_embedder().encode(texts, normalize_embeddings=True).tolist()
        _get_collection().add(ids=ids, documents=texts, metadatas=metas, embeddings=vectors)
        items = _docs()
        items.append({"id": doc_id, "name": name, "pages": len(reader.pages),
                      "chunks": len(texts), "facts": fact_count, "path": str(path)})
        _save_docs(items)
        return {"id": doc_id, "pages": len(reader.pages), "chunks": len(texts), "facts": fact_count}
    except Exception:
        path.unlink(missing_ok=True)
        raise


def get_documents():
    return _docs()


def remove_document(doc_id):
    items = _docs()
    item = next((x for x in items if x["id"] == doc_id), None)
    if not item:
        return
    _get_collection().delete(where={"document_id": doc_id})
    Path(item["path"]).unlink(missing_ok=True)
    _save_docs([x for x in items if x["id"] != doc_id])


PROMPT = """You are ATHENA, a precise academic document assistant.
Use ONLY the evidence below. Do not use outside knowledge or infer missing facts.
Lines containing "Faculty (...)" or a year label with a table noun (intake capacity / enrolment) are table facts.
They are authoritative: copy the numbers exactly as written, and do not combine numbers from different rows.
If the evidence does not answer the question, say: "The indexed document does not provide enough information to answer this."
Cite the relevant PDF page number inline as [Page N]. Do not invent citations.

EVIDENCE:
{evidence}

QUESTION: {question}
ANSWER:"""


def ask(question, top_k=3):
    t0 = time.perf_counter()
    qv = v1._get_embedder().encode([question], normalize_embeddings=True).tolist()[0]
    found = _get_collection().query(query_embeddings=[qv], n_results=top_k,
                                    include=["documents", "metadatas", "distances"])
    retrieval_ms = (time.perf_counter() - t0) * 1000
    docs = found.get("documents", [[]])[0]
    metas = found.get("metadatas", [[]])[0]
    if not docs:
        return {"answer": "I couldn't find indexed passages to answer that question.",
                "sources": [], "retrieval_ms": retrieval_ms, "generation_ms": 0}
    passages, sources = [], []
    for text, meta in zip(docs, metas):
        passages.append(f"[{meta['document']} — page {meta['page']}]\n{text}")
        key = (meta["document"], int(meta["page"]))
        if not any((s["document"], s["page"]) == key for s in sources):
            sources.append({"document": key[0], "page": key[1], "text": text})
    prompt = PROMPT.format(evidence="\n\n".join(passages), question=question)
    t1 = time.perf_counter()
    response = ollama.generate(model=MODEL, prompt=prompt, options={"temperature": 0.1})
    generation_ms = (time.perf_counter() - t1) * 1000
    return {"answer": response["response"].strip(), "sources": sources,
            "retrieval_ms": retrieval_ms, "generation_ms": generation_ms}


def get_runtime_info():
    return (f"Engine: v4 table-aware\nLLM: {MODEL}\nEmbeddings: {v1.EMBEDDER}\n"
            f"Vector store: ChromaDB (local, separate from V1)\nEmbedding device: CPU")


