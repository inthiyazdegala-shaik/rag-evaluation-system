import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd
import streamlit as st
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app, raise_server_exceptions=False)
st.title("RAG Evaluation Platform")
ask_tab, score_tab = st.tabs(["Ask your document", "Evaluation scores"])

with ask_tab:
    file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])
    question = st.text_input("Your question")
    if st.button("Get answer", disabled=not (file and question)):
        with st.spinner("Reading and answering..."):
            up = client.post("/documents/upload", files={"file": (file.name, file.getvalue())})
            if up.status_code != 200:
                st.error(up.json().get("detail", "Upload failed"))
                st.stop()
            name = up.json()["filename"]
            res = client.get(f"/documents/{name}/ask", params={"question": question})
        if res.status_code != 200:
            st.error("Could not get an answer. Check the PowerShell window for the error.")
        else:
            data = res.json()
            st.write(data["answer"])
            for source in data["sources"]:
                with st.expander(f"Page {source['page']} (match {source['score']})"):
                    st.write(source["text"])

with score_tab:
    path = ROOT / "results/evaluation_reports/evaluation_dataset_scores.csv"
    if not path.exists():
        st.info("No scores yet. Run evaluate.py first, then refresh this page.")
    else:
        table = pd.read_csv(path)
        averages = table.drop(columns="question").mean()
        for column, (name, value) in zip(st.columns(4), averages.items()):
            column.metric(name.replace("_", " ").capitalize(), f"{value:.2f}")
        st.bar_chart(averages)
        st.dataframe(table, hide_index=True)
        st.download_button("Download CSV", path.read_bytes(), "rag_scores.csv")
