from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


class RAGService:
    def __init__(self, kb_path: str) -> None:
        self.kb_path = Path(kb_path)
        self.index_path = self.kb_path.parent / "faiss_index"
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = self._load_or_build_vectorstore()
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

    def _load_or_build_vectorstore(self) -> FAISS:
        if self.index_path.exists() and any(self.index_path.iterdir()):
            logger.info("Loading FAISS index from %s", self.index_path)
            return FAISS.load_local(
                str(self.index_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )

        logger.info("Building FAISS index from knowledge base %s", self.kb_path)
        docs = self._load_documents()
        vectorstore = FAISS.from_documents(docs, self.embeddings)
        os.makedirs(self.index_path, exist_ok=True)
        vectorstore.save_local(str(self.index_path))
        return vectorstore

    def _load_documents(self) -> List[Document]:
        with self.kb_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)

        documents: List[Document] = []
        for item in raw_data["documents"]:
            chunks = chunk_text(item["content"])
            for idx, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "id": item["id"],
                            "category": item["category"],
                            "title": item["title"],
                            "chunk": idx,
                        },
                    )
                )
        return documents

    def retrieve_context(self, query: str) -> str:
        docs = self.retriever.invoke(query)
        if not docs:
            return ""
        lines = []
        for doc in docs:
            title = doc.metadata.get("title", "Unknown")
            category = doc.metadata.get("category", "unknown")
            lines.append(f"[{category}] {title}: {doc.page_content}")
        return "\n".join(lines)
