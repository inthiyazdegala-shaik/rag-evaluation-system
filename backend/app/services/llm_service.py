import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

def generate_answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in chunks)
    prompt = ("Answer in a full sentence using only the context and mention the page number. "
              "If the answer is not there, say you don't know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    response = client.models.generate_content(
        model=os.environ["GEMINI_MODEL"], contents=prompt)
    return response.text
