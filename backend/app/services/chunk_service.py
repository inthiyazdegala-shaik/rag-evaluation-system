from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)

def split_pages(pages: list[dict]) -> list[dict]:
    return [{"page": page["page"], "text": chunk}
            for page in pages
            for chunk in splitter.split_text(page["text"])]
