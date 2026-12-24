from functools import lru_cache

import faiss
from sentence_transformers import SentenceTransformer

@lru_cache
def get_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def search_chunks(question: str, chunks: list[dict], top_k: int = 2) -> list[dict]:
    model = get_model()
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    query = model.encode([question], normalize_embeddings=True)
    scores, ids = index.search(query, min(top_k, len(chunks)))
    return [{**chunks[i], "score": round(float(s), 3)} for s, i in zip(scores[0], ids[0])]
