import asyncio
import json
import os
import sys

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness,
)


async def main(path):
    load_dotenv()
    client = AsyncOpenAI(
        api_key=os.environ["GOOGLE_API_KEY"],
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        max_retries=6,
    )
    llm = llm_factory(os.environ["GEMINI_MODEL"], client=client, max_tokens=4096)
    emb = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    metrics = {
        "context_precision": (ContextPrecision(llm=llm), ["user_input", "reference", "retrieved_contexts"]),
        "context_recall": (ContextRecall(llm=llm), ["user_input", "reference", "retrieved_contexts"]),
        "faithfulness": (Faithfulness(llm=llm), ["user_input", "response", "retrieved_contexts"]),
        "answer_relevancy": (AnswerRelevancy(llm=llm, embeddings=emb, strictness=1), ["user_input", "response"]),
    }

    results = []
    for _, row in pd.read_csv(path).iterrows():
        sample = {
            "user_input": row["question"],
            "response": row["answer"],
            "reference": row["reference"],
            "retrieved_contexts": json.loads(row["contexts"]),
        }
        scores = {"question": row["question"]}
        for name, (metric, fields) in metrics.items():
            try:
                result = await metric.ascore(**{f: sample[f] for f in fields})
                scores[name] = round(float(result.value), 2)
            except Exception as error:
                scores[name] = None
                print(f"{name} failed: {str(error)[:300]}")
            await asyncio.sleep(5)  # stay within free-tier limits
        print(scores)
        results.append(scores)

    os.makedirs("results/evaluation_reports", exist_ok=True); table = pd.DataFrame(results)
    label = os.path.splitext(os.path.basename(path))[0]
    out = f"results/evaluation_reports/{label}_scores.csv"
    table.to_csv(out, index=False)
    print("\nAverage scores:")
    print(table.drop(columns="question").mean().round(2))
    print("Saved", out)


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "datasets/evaluation_dataset.csv"))
