import json
import requests
import sys
import os

# Add parent directory to path to import from rag module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'rag')))

try:
    from retriever import retrieve
except ImportError:
    print("Warning: Could not import 'retrieve' from 'rag.retriever'. Make sure the 'rag' folder is correctly configured.")
    def retrieve(query, **kwargs): return []

# Configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3" # or "mistral", "phi3", etc.

# --- AGENT 1: THE ANALYST ---
ANALYST_SYSTEM_PROMPT = """
You are a Financial Analyst Agent. Your job is to answer the user's question STRICTLY using the provided context.
Follow these rules:
1. Only use information from the Context.
2. If the answer is not in the context, say: "NOT_FOUND".
3. Provide a clear and concise answer.
4. Include citations in the format [Source: Filename].
"""

# --- AGENT 2: THE JUDGE (Guardrails) ---
JUDGE_SYSTEM_PROMPT = """
You are a Quality Control Judge for a Financial AI. 
You will be given:
1. A Context (document excerpts).
2. A Question.
3. A Proposed Answer.

Your task is to verify if the Proposed Answer is 100% supported by the Context.
Output ONLY a JSON object with these keys:
- "status": "APPROVED" or "REJECTED"
- "reason": A brief explanation if rejected, or "Verified" if approved.
- "score": A confidence score from 0 to 1 based on how well the answer is grounded.

Rules:
- If the Proposed Answer says "NOT_FOUND", and the information is indeed missing, status is "APPROVED".
- If the Proposed Answer contains facts NOT in the context, status is "REJECTED".
"""

def call_ollama(system_prompt, prompt):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": f"System: {system_prompt}\n\nUser: {prompt}",
        "stream": False
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json().get("response", "")
    except Exception as e:
        return f"Error connecting to Ollama: {e}"

def generate_answer_with_guardrails(user_query):
    # 1. Retrieval
    print(f"[*] Retrieving context for: {user_query}")
    chunks = retrieve(user_query, top_k=4)
    
    if not chunks:
        return "Δεν βρέθηκαν σχετικά έγγραφα στο dataset.", []

    context_text = "\n\n".join([f"Source: {c['metadata'].get('filename', 'Unknown')}\nContent: {c['text']}" for c in chunks])
    
    # 2. Agent 1: Generation
    print("[*] Agent 1 (Analyst) is generating answer...")
    analyst_prompt = f"Context:\n{context_text}\n\nQuestion: {user_query}"
    proposed_answer = call_ollama(ANALYST_SYSTEM_PROMPT, analyst_prompt)
    
    if "NOT_FOUND" in proposed_answer:
        return "Δεν βρέθηκε η πληροφορία στα διαθέσιμα έγγραφα.", chunks

    # 3. Agent 2: Verification (The Judge)
    print("[*] Agent 2 (Judge) is verifying the answer...")
    judge_prompt = f"Context:\n{context_text}\n\nQuestion: {user_query}\n\nProposed Answer: {proposed_answer}"
    judge_response_raw = call_ollama(JUDGE_SYSTEM_PROMPT, judge_prompt)
    
    try:
        # Try to parse JSON from judge
        # Sometimes LLMs wrap JSON in code blocks
        json_str = judge_response_raw.strip()
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0].strip()
            
        judge_result = json.loads(json_str)
    except:
        print(f"Warning: Judge returned non-JSON response: {judge_response_raw}")
        judge_result = {"status": "APPROVED", "score": 1.0} # Fallback

    # 4. Final Decision
    if judge_result.get("status") == "APPROVED" and judge_result.get("score", 0) >= 0.7:
        print("[+] Answer APPROVED by Judge.")
        return proposed_answer, chunks
    else:
        print(f"[-] Answer REJECTED by Judge. Reason: {judge_result.get('reason')}")
        return "Η απάντηση απορρίφθηκε από το σύστημα ελέγχου ποιότητας λόγω χαμηλής τεκμηρίωσης.", chunks

if __name__ == "__main__":
    query = input("Ask a question about your documents: ")
    answer, sources = generate_answer_with_guardrails(query)
    
    print("\n" + "="*50)
    print(f"FINAL ANSWER:\n{answer}")
    print("="*50)
    if sources:
        print("\nSources used:")
        for s in sources:
            print(f"- {s['metadata'].get('filename')} (Score: {1-s['distance']:.2f})")
