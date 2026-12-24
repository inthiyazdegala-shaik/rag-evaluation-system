from fastapi import FastAPI

app = FastAPI(title="RAG Evaluation Platform")


@app.get("/")
def home():
    return {"message": "RAG Evaluation API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}

from backend.app.routes.documents import router as documents_router
app.include_router(documents_router)
