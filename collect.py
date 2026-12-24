import json

import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import app

# (question, correct answer from the notes)
TESTS = [
    ("What is overfitting?", "A model memorises the training data and performs poorly on new data."),
    ("What are the three main types of learning?", "Supervised, unsupervised and reinforcement learning."),
    ("What does regression predict?", "A number, such as the price of a house."),
    ("Name a popular clustering algorithm.", "K-means."),
    ("What is recall?", "The fraction of actual positives that the model finds."),
]

client = TestClient(app)
rows = []
for question, reference in TESTS:
    r = client.get("/documents/machine_learning_notes.pdf/ask", params={"question": question})
    r.raise_for_status()
    data = r.json()
    rows.append({
        "question": question,
        "reference": reference,
        "answer": data["answer"],
        "contexts": json.dumps([f"[Page {s['page']}] {s['text']}" for s in data["sources"]]),
    })
    print("\nQ:", question, "\nA:", data["answer"])

pd.DataFrame(rows).to_csv("datasets/evaluation_dataset.csv", index=False)
print("\nSaved datasets/evaluation_dataset.csv")
