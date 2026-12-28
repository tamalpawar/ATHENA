"""ATHENA retrieval engine v2: relevance reranking, source diversity and stricter grounding."""
import json
import os
import re
import time
import uuid
from pathlib import Path

import chromadb
import ollama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "private_data"
UPLOADS = STORE / "uploads"
CHROMA = STORE / "vectors"
DOCS_FILE = STORE / "documents.json"
MODEL = os.getenv("ATHENA_MODEL", "qwen2.5:3b")
EMBEDDER = os.getenv("ATHENA_EMBEDDER", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE, OVERLAP = 850, 130
RETRIEVE_K = 15
FINAL_K = 4
UPLOADS.mkdir(parents=True, exist_ok=True)
_model = _embedder = _client = _collection = None

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "the", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "with", "according", "report",
    "document", "give", "tell", "provide", "please", "about", "does", "did"
}


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDER, device="cpu")
    return _embedder


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA))
        _collection = _client.get_or_create_collection(
            "athena_knowledge", metadata={"hnsw:space": "cosine"}
        )
    return _collection


def _docs():
    return json.loads(DOCS_FILE.read_text(encoding="utf-8")) if DOCS_FILE.exists() else []


def _save_docs(items):
    DOCS_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def _chunks(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    out, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary
        part = text[start:end].strip()
        if part:
            out.append(part)
        if end >= len(text):
            break
        start = max(end - OVERLAP, start + 1)
    return out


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
        for page_no, page in enumerate(reader.pages, 1):
            for chunk_no, chunk in enumerate(_chunks(page.extract_text() or "")):
                texts.append(chunk)
                metas.append({"document_id": doc_id, "document": name, "page": page_no})
                ids.append(f"{doc_id}_{page_no}_{chunk_no}")
        if not texts:
            raise ValueError(
                "No selectable text found. Scanned PDFs need OCR; this build currently supports text PDFs."
            )
        vectors = _get_embedder().encode(texts, normalize_embeddings=True).tolist()
        _get_collection().add(ids=ids, documents=texts, metadatas=metas, embeddings=vectors)
        items = _docs()
        items.append({"id": doc_id, "name": name, "pages": len(reader.pages),
                      "chunks": len(texts), "path": str(path)})
        _save_docs(items)
        return {"id": doc_id, "pages": len(reader.pages), "chunks": len(texts)}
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


def _terms(text):
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) > 1 and w not in STOPWORDS}


def _rerank(question, documents, metadatas, distances):
    q_terms = _terms(question)
    candidates = []
    for text, meta, distance in zip(documents, metadatas, distances):
        p_terms = _terms(text)
        lexical = len(q_terms & p_terms) / max(1, len(q_terms))
        semantic = max(0.0, min(1.0, 1.0 - float(distance)))
        # Semantic retrieval remains primary; lexical overlap breaks ties and
        # promotes exact names, years, programme titles and table labels.
        score = 0.72 * semantic + 0.28 * lexical
        candidates.append({"text": text, "meta": meta, "score": score,
                           "semantic": semantic, "lexical": lexical})
    candidates.sort(key=lambda x: x["score"], reverse=True)

    selected, page_counts = [], {}
    for item in candidates:
        key = (item["meta"].get("document"), int(item["meta"].get("page", 0)))
        if page_counts.get(key, 0) >= 2:
            continue
        selected.append(item)
        page_counts[key] = page_counts.get(key, 0) + 1
        if len(selected) >= FINAL_K:
            break
    return selected


def ask(question, top_k=FINAL_K):
    t0 = time.perf_counter()
    collection = _get_collection()
    count = collection.count()
    if count == 0:
        return {"answer": "I couldn't find indexed passages to answer that question.",
                "sources": [], "retrieval_ms": 0, "generation_ms": 0}

    qv = _get_embedder().encode([question], normalize_embeddings=True).tolist()[0]
    found = collection.query(
        query_embeddings=[qv], n_results=min(RETRIEVE_K, count),
        include=["documents", "metadatas", "distances"]
    )
    docs = found.get("documents", [[]])[0]
    metas = found.get("metadatas", [[]])[0]
    distances = found.get("distances", [[]])[0]
    ranked = _rerank(question, docs, metas, distances)[:max(1, min(top_k, FINAL_K))]
    retrieval_ms = (time.perf_counter() - t0) * 1000

    if not ranked or ranked[0]["score"] < 0.24:
        return {"answer": "The indexed document does not provide enough relevant information to answer this.",
                "sources": [], "retrieval_ms": retrieval_ms, "generation_ms": 0}

    passages, sources = [], []
    for item in ranked:
        meta, text = item["meta"], item["text"]
        page = int(meta["page"])
        passages.append(f"[Source: {meta['document']} | PDF page {page}]\n{text}")
        key = (meta["document"], page)
        if not any((s["document"], s["page"]) == key for s in sources):
            sources.append({"document": key[0], "page": key[1], "text": text,
                            "relevance_score": round(item["score"], 3)})

    prompt = f"""You are ATHENA, a precise academic document assistant.
Answer using ONLY the supplied evidence. Do not use outside knowledge.
If the evidence does not contain the requested fact, say exactly:
\"The indexed document does not provide enough information to answer this.\"
Never guess missing numbers, dates, names, rankings, or units.
For tables, only associate a value with a year/programme when the evidence clearly preserves that relationship.
If table column alignment is unclear, state that it is unclear rather than guessing.
Cite only the PDF page labels attached to evidence, using [Page N].
Do not claim that information is absent if it is explicitly present in the evidence.
Be concise and avoid repeating the question.

EVIDENCE:\n{chr(10).join(passages)}

QUESTION: {question}
ANSWER:"""
    t1 = time.perf_counter()
    response = ollama.generate(model=MODEL, prompt=prompt,
                               options={"temperature": 0.0, "num_ctx": 8192})
    generation_ms = (time.perf_counter() - t1) * 1000
    return {"answer": response["response"].strip(), "sources": sources,
            "retrieval_ms": retrieval_ms, "generation_ms": generation_ms}


def get_runtime_info():
    return (f"LLM: {MODEL}\nEmbeddings: {EMBEDDER}\n"
            "Vector store: ChromaDB (local)\nEmbedding device: CPU\n"
            "Retrieval: semantic + lexical reranking (v2)")
