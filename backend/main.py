from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import io
import json
import os
import csv
from backend.rag_service import (
    process_and_store_document, 
    chat_with_local_ai, 
    get_all_documents,
    reconcile_with_bank_rows,
    reconcile_with_sample_bank_statement,
)

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create uploads directory if not exists
UPLOAD_DIR = "local_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs("generated/evidence", exist_ok=True)
app.mount("/evidence", StaticFiles(directory="generated/evidence"), name="evidence")

@app.get("/")
async def root():
    return {"message": "FinDoc AI LOCAL API is running"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        result = await process_and_store_document(content, file.filename)
        return result
    except Exception as e:
        print(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
async def list_documents():
    try:
        docs = get_all_documents()
        return docs
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(query: str = Form(...), history: str = Form("[]")):
    try:
        history_list = json.loads(history)
        if not isinstance(history_list, list):
            history_list = []
        result = await chat_with_local_ai(query, history_list)
        return result
    except Exception as e:
        print(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reconcile")
async def reconcile(bank_csv: UploadFile = File(...)):
    try:
        content = await bank_csv.read()
        text = content.decode("utf-8-sig")
        bank_rows = list(csv.DictReader(io.StringIO(text)))
        result = reconcile_with_bank_rows(bank_rows)
        return result
    except Exception as e:
        print(f"Reconciliation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reconcile/demo")
async def reconcile_demo():
    try:
        return reconcile_with_sample_bank_statement()
    except Exception as e:
        print(f"Demo reconciliation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
