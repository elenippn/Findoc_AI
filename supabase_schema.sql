-- Enable the pgvector extension to work with embeddings
create extension if not exists vector;

-- Create a table for documents
create table if not exists documents (
  id uuid primary key default gen_random_uuid(),
  filename text not null,
  created_at timestamp with time zone default now()
);

-- Create a table for document chunks with embeddings
create table if not exists document_chunks (
  id uuid primary key default gen_random_uuid(),
  document_id uuid references documents(id) on delete cascade,
  content text not null,
  embedding vector(384), -- for all-MiniLM-L6-v2 which has 384 dimensions
  metadata jsonb,
  created_at timestamp with time zone default now()
);

-- Create a storage bucket for invoices
-- Run this in the Supabase Dashboard -> Storage
-- insert into storage.buckets (id, name) values ('invoices', 'invoices');

-- Create a function to search for document chunks
create or replace function match_document_chunks (
  query_embedding vector(384),
  match_threshold float,
  match_count int
)
returns table (
  id uuid,
  document_id uuid,
  content text,
  metadata jsonb,
  similarity float
)
language plpgsql
as $$
begin
  return query
  select
    document_chunks.id,
    document_chunks.document_id,
    document_chunks.content,
    document_chunks.metadata,
    1 - (document_chunks.embedding <=> query_embedding) as similarity
  from document_chunks
  where 1 - (document_chunks.embedding <=> query_embedding) > match_threshold
  order by document_chunks.embedding <=> query_embedding
  limit match_count;
end;
$$;
