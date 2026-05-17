import os
from huggingface_hub import login
from sentence_transformers import SentenceTransformer

hf_token = os.getenv("HUGGINGFACE_TOKEN")
if hf_token:
    login(token=hf_token)

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

def embed_texts(texts: list[str]) -> list[list[float]]:
    return model.encode(texts).tolist()

def embed_query(query: str) -> list[float]:
    return model.encode([query]).tolist()[0]
