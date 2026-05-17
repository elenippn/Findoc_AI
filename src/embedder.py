"""
Vector store management: embeddings + ChromaDB.
"""

import os
from typing import Any, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


_EMBED_MODEL = "all-MiniLM-L6-v2"
_COLLECTION_NAME = "findoc_documents"


class VectorStore:
    def __init__(self, persist_dir: str = "vector_store"):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.embedder = SentenceTransformer(_EMBED_MODEL)
        self.collection = self.client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict]) -> int:
        """Add document chunks to the vector store. Returns number added."""
        if not chunks:
            return 0

        normalized_chunks = []
        for chunk in chunks:
            chunk_id = chunk.get("id") or chunk.get("chunk_id")
            if not chunk_id:
                raise ValueError("Each chunk must include 'id' or 'chunk_id'.")
            metadata = dict(chunk.get("metadata", {}))
            if chunk.get("chunk_type") and "chunk_type" not in metadata:
                metadata["chunk_type"] = chunk["chunk_type"]
            normalized_chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk["text"],
                    "metadata": metadata,
                }
            )

        existing_ids = set(self.collection.get(ids=[c["id"] for c in normalized_chunks])["ids"])
        new_chunks = [c for c in normalized_chunks if c["id"] not in existing_ids]

        if not new_chunks:
            return 0

        texts = [c["text"] for c in new_chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()

        self.collection.add(
            ids=[c["id"] for c in new_chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[c["metadata"] for c in new_chunks],
        )
        return len(new_chunks)

    def search(
        self,
        query: str,
        n_results: int = 5,
        filename_filter: Optional[str] = None,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict]:
        """Semantic search. Optionally filter by filename or arbitrary Chroma metadata."""
        query_embedding = self.embedder.encode([query], show_progress_bar=False).tolist()

        where = dict(filters or {})
        if filename_filter:
            where["filename"] = filename_filter
        if not where:
            where = None

        total = self.collection.count()
        if total == 0:
            return []

        n = min(n_results, total)
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "score": round(1 - dist, 4),  # cosine similarity
                }
            )
        return hits

    def list_documents(self) -> list[str]:
        """Return list of unique filenames in the store."""
        if self.collection.count() == 0:
            return []
        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        seen = set()
        docs = []
        for m in all_meta:
            fn = m.get("filename", "unknown")
            if fn not in seen:
                seen.add(fn)
                docs.append(fn)
        return sorted(docs)

    def delete_document(self, filename: str) -> int:
        """Remove all chunks for a given filename."""
        all_data = self.collection.get(include=["metadatas"])
        ids_to_delete = [
            id_
            for id_, meta in zip(all_data["ids"], all_data["metadatas"])
            if meta.get("filename") == filename
        ]
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def get_document_text(self, filename: str) -> str:
        """Retrieve and reconstruct the full text of a document from its chunks."""
        results = self.collection.get(
            where={"filename": filename},
            include=["documents", "metadatas"]
        )
        
        if not results["ids"]:
            return ""
            
        # Sort chunks by index to preserve reading order
        indexed_chunks = []
        for doc, meta in zip(results["documents"], results["metadatas"]):
            idx = meta.get("chunk_index", 0)
            indexed_chunks.append((idx, doc))
            
        indexed_chunks.sort(key=lambda x: x[0])
        return "\n\n".join([c[1] for c in indexed_chunks])

    def count(self) -> int:
        return self.collection.count()
