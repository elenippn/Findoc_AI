# FinDoc AI: Forensic OCR & Document Auditor 📄

An advanced document ingestion and analysis pipeline designed for high-accuracy text extraction from challenging documents like receipts, invoices, and noisy images. This project combines **Ultra-Heavy OCR preprocessing**, **Ensemble Tesseract voting**, and **Generative AI refinement** (Gemini 2.0 Flash) to deliver structured and verified financial data.

---

## 🚀 Key Features

- **Forensic OCR Pipeline:** 
    - **Multi-Resolution Ensemble:** Processes images at multiple scales (2x, 3x) to capture both fine details and large text.
    - **Preprocessing Suite:** Applies CLAHE (illumination correction), Adaptive Thresholding, and Sharpening to handle shadows and low contrast.
    - **Voting System:** Runs Tesseract with different configurations (standard vs. numeric whitelist) across all image variants.
- **AI-Powered Audit:** Uses **Gemini 2.0 Flash** as a "Senior Forensic Auditor" to cross-verify OCR variants, correct errors, and reconstruct a perfect document representation.
- **Semantic RAG Integration:** 
    - **Vector Store:** Uses ChromaDB with Sentence Transformers (`all-MiniLM-L6-v2`) for efficient semantic search.
    - **Conversational AI:** Grounded Q&A with source citations, ensuring no hallucinations.
- **Sectional Scanning:** Multi-region analysis (Top, Mid, Bot) for targeted extraction.
- **Bank Reconciliation:** Logic to match extracted invoice amounts with bank statement records.

---

## 🛠 Project Structure

```text
├── app.py                  # Streamlit Dashboard (Main Entry Point)
├── src/                    # Core Logic
│   ├── document_processor.py # Forensic OCR & Preprocessing
│   ├── rag_agent.py          # RAG Pipeline & Bank Reconciliation
│   └── embedder.py           # Vector Store (ChromaDB) Management
├── rag/                    # RAG Components (Chunking, Retrieval)
├── ocr_tool/               # Batch processing scripts
├── data/                   # Sample documents and bank statements
├── crystal_photos/         # High-quality invoice dataset tools
└── noisy_photos/           # Noisy photo (CORD-v2) dataset tools
```

---

## 📦 Installation & Setup

### 1. System Dependencies
Install **Tesseract OCR**:
- **Ubuntu/Linux:** `sudo apt install tesseract-ocr tesseract-ocr-ell` (includes Greek support)
- **macOS:** `brew install tesseract`
- **Windows:** Download from [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki).

### 2. Python Environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the root:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## 🔍 Usage

### Launch the Interactive Dashboard
```bash
streamlit run app.py
```
1. **Upload** your invoices or receipts.
2. **Review** the "Forensic Dashboard" to see raw OCR variants and AI-refined text.
3. **Chat** with your documents in the RAG-enabled interface.

### Batch Processing
To process a large set of images at once:
```bash
python ocr_tool/scanner.py
```

### Generating Test Data
```bash
python generate_sample_invoices.py
```

---

## 🧪 How the Forensic Audit Works

Traditional OCR often fails on noisy receipts (e.g., misreading "8" as "B"). Our system solves this by:
1. **Generating Variants:** Creating 6+ different visual versions of the document.
2. **Parallel Extraction:** Extracting text from every variant.
3. **AI Voting:** The Gemini model analyzes all variants simultaneously, using financial context (like "Total = Sum of Items") to resolve discrepancies and output a 100% accurate reconstruction.

---
*Developed for the INFORM Challenge Makeathon 2026.*
