import json

from chunk_builder import build_chunks
from embedder import embed_texts
from vector_store import add_chunks
from retriever import retrieve

with open("data/mock_documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

all_chunks = []

for doc in documents:
    all_chunks.extend(build_chunks(doc))

texts = [chunk["text"] for chunk in all_chunks]
embeddings = embed_texts(texts)

add_chunks(all_chunks, embeddings)

# results = retrieve(
 #   query="Υπάρχει χρέωση για Cloud Hosting;",
  #  filters={"supplier_name": "TechCorp"},
  #  top_k=3
#) 
results = retrieve(
    query="Πόσο κοστίζουν τα Software License;",  # ← ΑΛΛΑΞΕ ΕΔΩ
    filters={"supplier_name": "DataSoft Inc"},    # ← ή και αυτό
    top_k=3
)

for r in results:
    print(r)
