from io import BytesIO
from pypdf import PdfReader

def extract_pages(filename: str, data: bytes) -> list[dict]:
    if filename.lower().endswith(".txt"):
        return [{"page": 1, "text": data.decode("utf-8", errors="ignore")}]
    reader = PdfReader(BytesIO(data))
    return [{"page": n, "text": p.extract_text() or ""}
            for n, p in enumerate(reader.pages, start=1)]
