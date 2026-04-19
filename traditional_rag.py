"""
Traditional RAG — Vector-based retrieval using ChromaDB + OpenAI embeddings.
Chunks the document, embeds each chunk, retrieves top-k similar chunks for a query.
"""

import time
from typing import List, Tuple
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI


class TraditionalRAG:
    def __init__(self, openai_api_key: str, model_name: str = "gpt-4o",
                 embedding_model: str = "text-embedding-3-small"):
        self.client = OpenAI(api_key=openai_api_key)
        self.model_name = model_name
        self.embedding_model = embedding_model

        # In-memory ChromaDB
        self.chroma_client = chromadb.Client()
        self.ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_api_key,
            model_name=embedding_model
        )
        # Fresh collection every run
        try:
            self.chroma_client.delete_collection("ld_docs")
        except Exception:
            pass
        self.collection = self.chroma_client.create_collection(
            name="ld_docs",
            embedding_function=self.ef
        )
        self.documents: List[str] = []

    # ── Ingestion ────────────────────────────────────────────────
    def load_documents(self, file_path: str) -> List[str]:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = self._chunk_text(text, chunk_size=400, overlap=80)
        self.documents = chunks
        return chunks

    def _chunk_text(self, text: str, chunk_size: int = 400, overlap: int = 80) -> List[str]:
        words = text.split()
        chunks, i = [], 0
        while i < len(words):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
            i += chunk_size - overlap
        return chunks

    def build_index(self, documents: List[str]) -> None:
        ids = [f"doc_{i}" for i in range(len(documents))]
        # ChromaDB accepts max 166 docs per call — batch it
        batch = 100
        for start in range(0, len(documents), batch):
            self.collection.add(
                documents=documents[start:start + batch],
                ids=ids[start:start + batch]
            )

    # ── Retrieval + Generation ────────────────────────────────────
    def retrieve(self, query: str, top_k: int = 5) -> Tuple[List[str], float]:
        t0 = time.time()
        results = self.collection.query(query_texts=[query], n_results=top_k)
        elapsed = time.time() - t0
        return results["documents"][0], elapsed

    def generate_answer(self, query: str, context_chunks: List[str]) -> Tuple[str, float]:
        context = "\n\n---\n\n".join(context_chunks)
        prompt = f"""You are an L&D assistant. Answer the question using ONLY the context below.
If the context does not contain enough information, say so clearly.

Context:
{context}

Question: {query}

Answer:"""
        t0 = time.time()
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=600
        )
        elapsed = time.time() - t0
        return response.choices[0].message.content.strip(), elapsed

    def query(self, question: str, top_k: int = 5) -> dict:
        chunks, retrieval_time = self.retrieve(question, top_k)
        answer, gen_time = self.generate_answer(question, chunks)
        return {
            "answer": answer,
            "retrieved_chunks": chunks,
            "retrieval_time": retrieval_time,
            "generation_time": gen_time,
            "total_time": retrieval_time + gen_time,
            "num_chunks": len(chunks),
            "method": "Traditional RAG (Vector Search)"
        }
