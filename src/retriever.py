import os
import re
import glob

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

load_dotenv()  # loads OPENAI_API_KEY from .env

DATA_DIR = "data"
DB_DIR = "chroma_store"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small, runs on your laptop, free


# 1. LOAD ---- read each transcript, throw away the VTT timestamps
def load_transcripts():

    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.vtt"):
        lines = []
        for line in open(path):
            line = line.strip()
            if not line or line == "WEBVTT" or "-->" in line:
                continue
            lines.append(line)
        text = " ".join(lines)

        session = re.search(r"Session[ _]*(\d+)", path).group(1)

        docs.append(Document(page_content=text, metadata={"session": session}))

    return docs


# 2. BUILD ---- chunk, embed once, and keep it on disk so we don't re-embed
def load_store(db_dir=DB_DIR):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if os.path.exists(db_dir):
        return Chroma(persist_directory=db_dir, embedding_function=embeddings)

    docs = load_transcripts()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    return Chroma.from_documents(chunks, embeddings, persist_directory=db_dir)


# 3. RERANK ---- fetch many candidates, re-score each one against the question, keep the best k
class RerankRetriever:
    def __init__(self, store, k=5, candidates=20):
        self.store = store
        self.k = k
        self.candidates = candidates
        self.model = CrossEncoder(RERANK_MODEL)

    def invoke(self, question):
        docs = self.store.similarity_search(question, k=self.candidates)
        scores = self.model.predict([(question, d.page_content) for d in docs])
        ranked = sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in ranked[: self.k]]


def build_retriever(db_dir=DB_DIR, k=10, rerank=False, candidates=20):
    store = load_store(db_dir)
    if rerank:
        return RerankRetriever(store, k, candidates)
    return store.as_retriever(search_kwargs={"k": k})


# 4. TRY IT ---- python src/retriever.py
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("what is regression testing?")
    
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content[:150]}...\n")