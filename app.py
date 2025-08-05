from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import requests
import PyPDF2
import io
import torch
import numpy as np
import re
import logging

# ─── Setup Logging ──────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI()

# ─── Device Detection ──────────────────────────────────────────────────────────
device_id = 0 if torch.cuda.is_available() else -1
device_name = "GPU" if device_id == 0 else "CPU"
logging.info(f"Using device: {device_name}")

# ─── Models ────────────────────────────────────────────────────────────────────
embedder = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cuda" if device_id == 0 else "cpu"
)

qa_pipeline = pipeline(
    "question-answering",
    model="distilbert-base-uncased-distilled-squad",
    device=device_id
)

# ─── FAISS Setup ───────────────────────────────────────────────────────────────
EMBED_DIM = embedder.get_sentence_embedding_dimension()
index = faiss.IndexFlatL2(EMBED_DIM)
chunks: list[str] = []
full_pdf_text: str = ""


# ─── PDF Processing ────────────────────────────────────────────────────────────
def download_and_extract_pdf(url: str) -> tuple[list[str], str]:
    """Download PDF and return (text_chunks, full_text)."""
    logging.info(f"Downloading PDF from: {url}")
    try:
        resp = requests.get(url, timeout=20)
        if resp.status_code != 200:
            raise HTTPException(status_code=400, detail=f"Unable to fetch PDF: HTTP {resp.status_code}")

        reader = PyPDF2.PdfReader(io.BytesIO(resp.content))
        text_chunks = []
        full_text = ""

        for page in reader.pages:
            text = page.extract_text() or ""
            full_text += text + " "
            for i in range(0, len(text), 1000):  # bigger chunks to avoid cutting sentences
                text_chunks.append(text[i:i+1000])

        if not text_chunks:
            raise HTTPException(status_code=422, detail="PDF contained no extractable text.")

        return text_chunks, full_text

    except Exception as e:
        logging.exception("Failed to read or parse PDF")
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {e}")


# ─── FAISS Indexing ────────────────────────────────────────────────────────────
def build_faiss_index(texts: list[str]) -> None:
    global chunks, index
    chunks = texts
    embs = embedder.encode(texts, convert_to_numpy=True).astype("float32")
    index.reset()
    index.add(embs)
    logging.info(f"Built FAISS index with {len(texts)} chunks")


def retrieve_top_chunks(query: str, k: int = 3) -> list[str]:
    if not chunks:
        return []
    q_emb = embedder.encode([query], convert_to_numpy=True).astype("float32")
    dists, ids = index.search(q_emb, min(k, len(chunks)))
    return [chunks[i] for i in ids[0] if i < len(chunks)]


# ─── QA Logic ─────────────────────────────────────────────────────────────────
def generate_answer(question: str, full_text: str) -> str:
    q_low = question.lower()

    # 1) Exact sentence match using keywords
    keywords = [
        "grace period",
        "waiting period",
        "maternity",
        "organ donor",
        "no claim",
        "preventive health check",
        "hospital",
        "AYUSH",
        "room rent",
        "ICU"
    ]

    for kw in keywords:
        if kw in q_low:
            # Return first sentence in PDF that contains the keyword
            pattern = rf'([^.]*\b{re.escape(kw)}\b[^.]*\.)'
            match = re.search(pattern, full_text, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip()

    # 2) Fallback to extractive QA using top semantic chunks
    top_ctx = retrieve_top_chunks(question, k=3)
    if not top_ctx:
        return "No answer found in document."

    context = " ".join(top_ctx)
    try:
        out = qa_pipeline(question=question, context=context)
        answer = out.get("answer", "").strip()
        if len(answer.split()) < 3:  # Avoid 1‐2 word nonsense
            return context.split(".")[0].strip() + "."
        return answer
    except Exception as e:
        logging.exception("QA pipeline failed")
        return "No answer found."


# ─── Request Model ────────────────────────────────────────────────────────────
class HackRxRequest(BaseModel):
    documents: str
    questions: list[str]


# ─── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/hackrx/run")
async def hackrx_run(req: HackRxRequest):
    global full_pdf_text

    # Step 1: Download & process PDF
    chunks, full_pdf_text = download_and_extract_pdf(req.documents)

    # Step 2: Build FAISS for semantic search
    build_faiss_index(chunks)

    # Step 3: Answer up to 5 questions
    results = [generate_answer(q, full_pdf_text) for q in req.questions[:5]]
    return {"answers": results}


@app.get("/")
async def root():
    return {"message": "HackRx Backend Running with Exact Sentence Extraction!"}
