from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile
from backend.app.services.pdf_service import extract_pages

router = APIRouter(prefix="/documents", tags=["Documents"])
UPLOAD_DIR = Path("backend/storage/uploads")
MAX_SIZE = 10 * 1024 * 1024

@router.post("/upload")
def upload_document(file: UploadFile):
    name = Path(file.filename).name
    if not name.lower().endswith((".pdf", ".txt")):
        raise HTTPException(400, "Only PDF and TXT files are allowed")
    data = file.file.read()
    if len(data) > MAX_SIZE:
        raise HTTPException(400, "File is larger than 10 MB")
    try:
        pages = extract_pages(name, data)
    except Exception:
        raise HTTPException(400, "Could not read this file")
    text = "".join(page["text"] for page in pages)
    if not text.strip():
        raise HTTPException(400, "No text found. Is it a scanned PDF?")
    (UPLOAD_DIR / name).write_bytes(data)
    return {"filename": name, "pages": len(pages),
            "characters": len(text), "preview": text[:500]}

from backend.app.services.chunk_service import split_pages

@router.get("/{filename}/chunks")
def get_chunks(filename: str):
    path = UPLOAD_DIR / Path(filename).name
    if not path.is_file():
        raise HTTPException(404, "File not found. Upload it first.")
    chunks = split_pages(extract_pages(path.name, path.read_bytes()))
    return {"total_chunks": len(chunks), "first_chunks": chunks[:3]}

from backend.app.services.retrieval_service import search_chunks

@router.get("/{filename}/search")
def search_document(filename: str, question: str):
    path = UPLOAD_DIR / Path(filename).name
    if not path.is_file():
        raise HTTPException(404, "File not found. Upload it first.")
    chunks = split_pages(extract_pages(path.name, path.read_bytes()))
    return {"question": question, "results": search_chunks(question, chunks)}

from backend.app.services.llm_service import generate_answer

@router.get("/{filename}/ask")
def ask_document(filename: str, question: str):
    found = search_document(filename, question)["results"]
    return {"question": question,
            "answer": generate_answer(question, found),
            "sources": found}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
