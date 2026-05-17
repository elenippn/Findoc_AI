import json
from chunk_builder import build_chunks

# Test Step 4: Verify chunks are created correctly
print("=== STEP 4: Testing Chunk Building ===\n")

with open("data/mock_documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

all_chunks = []

for doc in documents:
    chunks = build_chunks(doc)
    all_chunks.extend(chunks)

print(f"Total chunks created: {len(all_chunks)}\n")

for i, chunk in enumerate(all_chunks, 1):
    print(f"--- Chunk {i} ---")
    print(f"ID: {chunk['chunk_id']}")
    print(f"Type: {chunk['chunk_type']}")
    print(f"Text: {chunk['text']}")
    print(f"Metadata: {chunk['metadata']}")
    print()

print("[OK] Chunk building test completed successfully!")
