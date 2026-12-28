import json, os, re, time, uuid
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
UPLOADS.mkdir(parents=True, exist_ok=True)
_model = _embedder = _client = _collection = None

def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDER, device="cpu")
    return _embedder

def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA))
        _collection = _client.get_or_create_collection("athena_knowledge", metadata={"hnsw:space":"cosine"})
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
        if part: out.append(part)
        if end >= len(text): break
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
                metas.append({"document_id":doc_id, "document":name, "page":page_no})
                ids.append(f"{doc_id}_{page_no}_{chunk_no}")
        if not texts:
            raise ValueError("No selectable text found. Scanned PDFs need OCR; this build currently supports text PDFs.")
        vectors = _get_embedder().encode(texts, normalize_embeddings=True).tolist()
        _get_collection().add(ids=ids, documents=texts, metadatas=metas, embeddings=vectors)
        items = _docs()
        items.append({"id":doc_id,"name":name,"pages":len(reader.pages),"chunks":len(texts),"path":str(path)})
        _save_docs(items)
        return {"id":doc_id,"pages":len(reader.pages),"chunks":len(texts)}
    except Exception:
        path.unlink(missing_ok=True)
        raise

def get_documents():
    return _docs()

def remove_document(doc_id):
    items = _docs()
    item = next((x for x in items if x["id"] == doc_id), None)
    if not item: return
    _get_collection().delete(where={"document_id":doc_id})
    Path(item["path"]).unlink(missing_ok=True)
    _save_docs([x for x in items if x["id"] != doc_id])

def ask(question, top_k=5):
    t0 = time.perf_counter()
    qv = _get_embedder().encode([question], normalize_embeddings=True).tolist()[0]
    found = _get_collection().query(query_embeddings=[qv], n_results=top_k,
                                    include=["documents","metadatas","distances"])
    retrieval_ms = (time.perf_counter()-t0)*1000
    docs = found.get("documents", [[]])[0]
    metas = found.get("metadatas", [[]])[0]
    if not docs:
        return {"answer":"I couldn't find indexed passages to answer that question.","sources":[],"retrieval_ms":retrieval_ms,"generation_ms":0}
    passages, sources = [], []
    for text, meta in zip(docs, metas):
        passages.append(f"[{meta['document']} — page {meta['page']}]\n{text}")
        key = (meta["document"], int(meta["page"]))
        if not any((s["document"],s["page"]) == key for s in sources):
            sources.append({"document":key[0],"page":key[1],"text":text})
    prompt = f"""You are ATHENA, a precise academic document assistant.
Use ONLY the evidence below. Do not use outside knowledge or infer missing facts.
If the evidence does not answer the question, explicitly say: "The indexed document does not provide enough information to answer this."
Cite the relevant PDF page number inline as [Page N]. Do not invent citations.
Be concise and distinguish direct statements from reasonable interpretation.

EVIDENCE:
{chr(10).join(passages)}

QUESTION: {question}
ANSWER:"""
    t1 = time.perf_counter()
    response = ollama.generate(model=MODEL, prompt=prompt, options={"temperature":0.1})
    generation_ms = (time.perf_counter()-t1)*1000
    return {"answer":response["response"].strip(),"sources":sources,
            "retrieval_ms":retrieval_ms,"generation_ms":generation_ms}

def get_runtime_info():
    return f"LLM: {MODEL}\nEmbeddings: {EMBEDDER}\nVector store: ChromaDB (local)\nEmbedding device: CPU"
