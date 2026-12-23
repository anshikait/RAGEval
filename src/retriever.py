
import os
import re
import glob

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()  

DATA_DIR = "data"
DB_DIR = "chroma_store"


# 1. LOAD ---- read each transcript, throw away the VTT timestamps
def load_transcripts():

    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.vtt"):
        lines = []
        with open(path, encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line or line == "WEBVTT" or "-->" in line:
                    continue
                lines.append(line)

        text = " ".join(lines)

        session_match = re.search(r"Session[ _]*(\d+)", path)
        if not session_match:
            continue

        session = session_match.group(1)

        docs.append(
            Document(
                page_content=text,
                metadata={"session": session}
            )
        )

    return docs


# 2. BUILD ---- chunk, embed once, and keep it on disk

import time


def load_store():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Reuse an existing completed database
    if os.path.exists(DB_DIR):
        store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings
        )

        if store._collection.count() > 0:
            return store

    docs = load_transcripts()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    print(f"Total chunks: {len(chunks)}")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

    print(f"Successfully embedded {len(chunks)} chunks!")

    return vector_store



# 3. RETRIEVER
def build_retriever():
    return load_store().as_retriever(
        search_kwargs={"k": 5}
    )


# 4. TRY IT ---- python src/retriever.py
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("what is regression testing?")

    for r in results:
        print(
            f"[Session {r.metadata['session']}] "
            f"{r.page_content[:150]}...\n"
        )
