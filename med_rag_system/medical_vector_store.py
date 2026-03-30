"""
ChromaDB + RecursiveCharacterTextSplitter, метаданные source = имя файла.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .openai_proxy_client import OpenAIProxyClient

logger = logging.getLogger(__name__)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


class MedicalVectorStore:
    def __init__(
        self,
        llm_client: OpenAIProxyClient,
        collection_name: str = "medical_internal_rag",
        persist_directory: str = "./medical_chroma_db",
    ) -> None:
        self.llm_client = llm_client
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(path=persist_directory)
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def count(self) -> int:
        return self.collection.count()

    def index_directory(self, docs_dir: Path, force_reindex: bool = False) -> None:
        """Индексация всех .txt из каталога; при force_reindex — пересоздать коллекцию."""
        if force_reindex and self.count() > 0:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        if self.count() > 0:
            logger.info("Индексация пропущена: в коллекции уже %s чанков", self.count())
            return

        files = sorted(docs_dir.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"В {docs_dir} нет .txt файлов")

        all_docs: List[str] = []
        all_metas: List[Dict[str, Any]] = []
        all_ids: List[str] = []

        for path in files:
            text = path.read_text(encoding="utf-8")
            chunks = self.splitter.split_text(text)
            for i, chunk in enumerate(chunks):
                cid = f"{path.stem}_{i}"
                all_ids.append(cid)
                all_docs.append(chunk)
                all_metas.append({"source": path.name})

        logger.info("Подготовлено %s чанков из %s файлов", len(all_docs), len(files))

        batch = 16
        for start in range(0, len(all_docs), batch):
            end = min(start + batch, len(all_docs))
            emb = self.llm_client.get_embeddings(all_docs[start:end])
            self.collection.add(
                ids=all_ids[start:end],
                documents=all_docs[start:end],
                embeddings=emb,
                metadatas=all_metas[start:end],
            )

        logger.info("Индексация завершена: %s чанков в ChromaDB", self.collection.count())

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        q_emb = self.llm_client.get_embeddings([query])[0]
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        out: List[Dict[str, Any]] = []
        if not res.get("documents") or not res["documents"][0]:
            return out
        for i in range(len(res["documents"][0])):
            meta = res["metadatas"][0][i] or {}
            out.append(
                {
                    "text": res["documents"][0][i],
                    "source": meta.get("source", ""),
                    "distance": res["distances"][0][i] if res.get("distances") else None,
                }
            )
        return out

