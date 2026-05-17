# FinDoc AI - Fully Functional Chatbot

An AI agent that answers questions about invoices and receipts, featuring a RAG pipeline and bank reconciliation.

## Tech Stack
- **Frontend**: React + TailwindCSS + Lucide Icons
- **Backend**: FastAPI + Python
- **Database**: Supabase (PostgreSQL with `pgvector` for embeddings)
- **AI**: Claude API (Anthropic) for RAG analysis
- **Embeddings**: Local `all-MiniLM-L6-v2` via `sentence-transformers`

## Setup Instructions

### 1. Database Setup (Supabase)
1. Create a new Supabase project.
2. Run the SQL found in `supabase_schema.sql` in the Supabase SQL Editor.
3. Create a storage bucket named `invoices` in the Supabase Dashboard.

### 2. Backend Setup
1. Navigate to the `backend` directory.
2. Create a `.env` file with the following:
   ```env
   ANTHROPIC_API_KEY=your_anthropic_key
   SUPABASE_URL=your_supabase_url
   SUPABASE_SERVICE_KEY=your_supabase_service_role_key
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the server:
   ```bash
   uvicorn main:app --reload
   ```

### 3. Frontend Setup
1. Navigate to the `frontend` directory.
2. Install dependencies:
   ```bash
   npm install
   ```
3. Run the development server:
   ```bash
   npm run dev
   ```

## Core Features
- **Upload Panel**: Drag & drop PDF/Images to Supabase Storage.
- **RAG Chat**: Ask questions about invoices. Claude answers based strictly on document context.
- **Citations**: Every answer includes a badge showing the source filename.
- **Bank Reconciliation**: Upload a bank CSV to automatically match invoice amounts against transactions.
