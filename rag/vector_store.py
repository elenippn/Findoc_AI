import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="financial_documents"
)

def add_chunks(chunks: list[dict], embeddings: list[list[float]]):
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                **c["metadata"],
                "chunk_type": c["chunk_type"]
            }
            for c in chunks
        ]
    )
