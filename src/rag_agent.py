"""
Guarded RAG agent for financial document Q&A.

This is the LLM Agent / Guardrails / Answer Generation layer:
- receives a user query,
- uses retrieved Chroma chunks,
- builds a strict grounded prompt,
- refuses low-confidence or unsupported answers,
- returns citations tied to chunk metadata,
- can optionally run an Ollama judge pass when available.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Optional

from .embedder import VectorStore


DEFAULT_MIN_SCORE = 0.45
DEFAULT_SOURCE_SCORE = 0.35

# Keep the customer-facing fallback readable even if older files had mojibake.
NO_ANSWER = "Δεν βρέθηκε στο διαθέσιμο dataset."

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3:latest"


_SYSTEM_PROMPT = f"""You are FinDoc AI, a financial document assistant for invoices and receipts.

You must answer ONLY from the DOCUMENT CONTEXT provided in the user message.
Do not use outside knowledge. Do not infer facts that are not explicitly present.
Your audience is a non-technical customer, so answer naturally and directly.

Hard rules:
1. If the context does not contain the answer, reply exactly: "{NO_ANSWER}"
2. If the retrieved evidence is weak, reply exactly: "{NO_ANSWER}"
3. Every factual claim must include a citation.
4. Citations must use this customer-facing format: Πηγή: filename
5. Preserve numeric values and currencies exactly as they appear in the context.
6. Answer in the same language as the user's question.
7. Answer the specific question first, then add the citation.
8. Be concise. Do not explain these rules to the user.
"""


_JUDGE_SYSTEM_PROMPT = """You are a quality-control judge for a RAG financial assistant.
Verify whether the proposed answer is fully grounded in the provided context.
Output only JSON:
{"status": "APPROVED" | "REJECTED", "reason": "string", "score": 0.0}

Reject if the answer contains facts, amounts, dates, suppliers, or citations that are not present in context.
Approve exact not-found fallback answers when the context does not contain the answer.
"""


def call_ollama(system_prompt: str, prompt: str) -> str:
    """Call local Ollama if it is installed and running; otherwise return an empty string."""
    try:
        import requests
    except ModuleNotFoundError:
        return ""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": f"System: {system_prompt}\n\nUser: {prompt}",
        "stream": False,
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        return response.json().get("response", "")
    except Exception:
        return ""


def _is_greek(text: str) -> bool:
    return bool(re.search(r"[\u0370-\u03ff]", text))


def _fallback_answer(query: str = "") -> str:
    return NO_ANSWER


def _hit_score(hit: dict) -> float:
    try:
        return float(hit.get("score", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _filter_hits(hits: list[dict], min_score: float) -> list[dict]:
    return [hit for hit in hits if _hit_score(hit) >= min_score]


def _exact_numeric_tokens(query: str) -> list[str]:
    return [token for token in re.findall(r"\d{5,}", query)]


def _exact_tax_id_tokens(query: str) -> list[str]:
    return re.findall(r"\b[0-9]{2,3}-[0-9]{2,3}-[0-9]{3,4}\b", query)


def _lexical_hits_for_numeric_tokens(query: str, vector_store: VectorStore, limit: int = 6) -> list[dict]:
    tokens = _exact_numeric_tokens(query) + _exact_tax_id_tokens(query)
    if not tokens:
        return []

    try:
        data = vector_store.collection.get(include=["documents", "metadatas"])
    except Exception:
        return []

    matches = []
    matched_filenames = set()
    documents = data.get("documents", [])
    metadatas = data.get("metadatas", [])
    for doc, meta in zip(documents, metadatas):
        text = str(doc)
        matched_tokens = [token for token in tokens if token in text]
        if not matched_tokens:
            continue
        chunk_type = str((meta or {}).get("chunk_type", ""))
        field_name = str((meta or {}).get("field_name", ""))
        filename = (meta or {}).get("filename") or (meta or {}).get("file_name")
        if filename:
            matched_filenames.add(filename)
        score = 1.0
        if field_name in {"seller_tax_id", "client_tax_id"}:
            score = 1.3
        elif field_name == "invoice_number":
            score = 1.2
        elif chunk_type == "section":
            score = 1.05
        matches.append({"text": text, "metadata": meta or {}, "score": score})

    desired_field = _desired_field_for_query(query)
    important_fields = {"invoice_number", "total_amount", "vat", "subtotal", "supplier_name", "seller_tax_id", "client_tax_id", "issue_date"}
    for doc, meta in zip(documents, metadatas):
        meta = meta or {}
        filename = meta.get("filename") or meta.get("file_name")
        field_name = str(meta.get("field_name", ""))
        if filename in matched_filenames and field_name in important_fields:
            score = 1.35 if field_name == desired_field else 1.1
            matches.append({"text": str(doc), "metadata": meta, "score": score})

    matches.sort(key=lambda hit: _hit_score(hit), reverse=True)
    return matches[:limit]


def _merge_ranked_hits(primary: list[dict], secondary: list[dict], limit: int) -> list[dict]:
    merged = []
    seen = set()
    for hit in primary + secondary:
        meta = hit.get("metadata", {})
        key = (
            meta.get("document_id"),
            meta.get("filename") or meta.get("file_name"),
            meta.get("chunk_type"),
            meta.get("field_name"),
            meta.get("line_item_id"),
            meta.get("section"),
            hit.get("text", "")[:80],
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(hit)
        if len(merged) >= limit:
            break
    return merged


def _citation_for_hit(hit: dict) -> str:
    meta = hit.get("metadata", {})
    filename = meta.get("filename") or meta.get("file_name") or "unknown"
    return f"Πηγή: {filename}"


def _build_context(hits: list[dict]) -> str:
    if not hits:
        return "No relevant document excerpts found."

    parts = []
    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {})
        filename = meta.get("filename") or meta.get("file_name") or "unknown"
        chunk_type = meta.get("chunk_type") or "chunk"
        field_name = meta.get("field_name") or ""
        section = meta.get("section") or ""
        line_item_id = meta.get("line_item_id") or ""
        citation = _citation_for_hit(hit)

        parts.append(
            "\n".join(
                [
                    f"[Excerpt {i}]",
                    f"filename: {filename}",
                    f"chunk_type: {chunk_type}",
                    f"field_name: {field_name}",
                    f"section: {section}",
                    f"line_item_id: {line_item_id}",
                    f"relevance_score: {_hit_score(hit):.4f}",
                    f"required_citation: {citation}",
                    "text:",
                    str(hit.get("text", "")),
                ]
            )
        )
    return "\n\n---\n\n".join(parts)


def _build_user_prompt(query: str, hits: list[dict]) -> str:
    context = _build_context(hits)
    return f"""DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}

Answer using only DOCUMENT CONTEXT. If the answer is absent or uncertain, return the fallback sentence exactly.
If the question identifies a document by invoice number, refer to that invoice number in the answer text and keep the filename for the citation."""


def _requested_document_label(query: str, filename: str) -> str:
    """Use the user's document reference in prose, while keeping the filename for citations."""
    query_l = query.lower()

    invoice_number = re.search(r"\binvoice\s*(?:#|no\.?|number)?\s*(\d{5,})\b", query_l)
    if invoice_number:
        return f"invoice {invoice_number.group(1)}"

    bare_number = re.search(r"\b(\d{5,})\b", query_l)
    if bare_number and ("invoice" in query_l or "τιμολ" in query_l):
        return f"invoice {bare_number.group(1)}"

    if re.search(r"\bbatch[\w.-]*\.(?:jpg|jpeg|png|pdf)\b", query_l):
        return filename

    return filename


def _expand_query_for_retrieval(query: str) -> str:
    """Add lightweight English finance terms for the current English embedding model."""
    if not _is_greek(query):
        return query

    expansions = []
    query_l = query.lower()
    term_map = {
        "συνολ": "total amount",
        "ποσ": "amount",
        "τιμολογ": "invoice",
        "προμηθευ": "supplier",
        "αφμ": "tax id VAT ID",
        "ημερομην": "date issue date",
        "φπα": "VAT tax",
        "γραμμ": "line item",
        "χρεω": "charge line item",
        "αριθμ": "invoice number",
    }
    term_map.update(
        {
            "συνολ": "total amount",
            "ποσ": "amount",
            "τιμολογ": "invoice",
            "προμηθευ": "supplier",
            "αφμ": "tax id VAT ID",
            "ημερομην": "date issue date",
            "φπα": "VAT tax",
            "γραμμ": "line item",
            "χρεω": "charge line item",
            "αριθμ": "invoice number",
            "αξια": "amount value",
            "αξία": "amount value",
        }
    )
    for greek_stem, english_terms in term_map.items():
        if greek_stem in query_l:
            expansions.append(english_terms)

    return f"{query} {' '.join(expansions)}".strip()


def _desired_field_for_query(query: str) -> str:
    query_l = query.lower()
    if "total" in query_l or "συνολ" in query_l:
        return "total_amount"
    if "vat" in query_l or "φπα" in query_l or "φ.π.α" in query_l:
        return "vat"
    if "supplier" in query_l or "προμηθευ" in query_l or "seller" in query_l:
        return "supplier_name"
    if "date" in query_l or "ημερομην" in query_l:
        return "issue_date"
    if "invoice number" in query_l or "invoice no" in query_l or "αριθμ" in query_l:
        return "invoice_number"
    return ""


def _is_line_item_query(query: str) -> bool:
    query_l = query.lower()
    return any(term in query_l for term in ["charge", "χρεω", "line item", "υπάρχει", "item"])


def _is_out_of_scope_query(query: str) -> bool:
    query_l = query.lower()
    return any(
        term in query_l
        for term in [
            "ceo",
            "chief executive",
            "διευθύνων",
            "διευθυνων",
            "γενικός διευθυντής",
            "γενικος διευθυντης",
        ]
    )


def _contextualize_query(query: str, conversation_history: list[dict]) -> str:
    """Append the recent invoice/document reference for short follow-up questions."""
    if not conversation_history:
        return query

    query_l = query.lower()
    has_current_anchor = bool(re.search(r"\d{5,}|batch[\w.-]*|invoice\s+(?:#|no\.?|number)?\s*\d{5,}", query_l))
    has_explicit_reference = bool(re.search(r"\d{5,}|batch[\w.-]*", query_l))
    generic_document_reference = (
        bool(re.search(r"\binvoice\b", query_l))
        or "τιμολ" in query_l
        or "έγγραφο" in query_l
        or "εγγραφο" in query_l
    ) and not has_explicit_reference
    follow_up_cues = [
        "αυτό",
        "αυτο",
        "ίδιο",
        "ιδιο",
        "εκείνο",
        "εκεινο",
        "συγκεκριμένο",
        "συγκεκριμενο",
        "this",
        "same",
        "specific",
        "current",
        "it",
    ]
    if has_current_anchor or not (generic_document_reference or any(cue in query_l for cue in follow_up_cues)):
        return query

    previous_turns = conversation_history[-6:]
    if previous_turns and str(previous_turns[-1].get("content", "")).strip() == query.strip():
        previous_turns = previous_turns[:-1]

    recent_text = "\n".join(str(turn.get("content", "")) for turn in previous_turns)
    filenames = re.findall(r"[\w(). -]+\.(?:jpg|jpeg|png|pdf)", recent_text, flags=re.IGNORECASE)
    invoice_numbers = re.findall(r"\b\d{5,}\b", recent_text)
    hints = []
    if invoice_numbers:
        hints.append(f"invoice {invoice_numbers[-1]}")
    if filenames:
        hints.append(filenames[-1].strip())
    return f"{query} {' '.join(hints)}".strip() if hints else query


def _canonical_filename_key(filename: str) -> str:
    stem = re.sub(r"^\d+_", "", filename.lower())
    return stem.replace(" ", "")


def _invoice_numbers_by_filename(hits: list[dict]) -> dict[str, str]:
    invoice_numbers = {}
    for hit in hits:
        meta = hit.get("metadata", {})
        filename = meta.get("filename") or meta.get("file_name") or ""
        if not filename:
            continue
        text = str(hit.get("text", ""))
        if str(meta.get("field_name", "")).lower() == "invoice_number":
            value = _extract_field_from_text(text, "invoice_number")
        else:
            match = re.search(r"\binvoice_number\s*[=:]\s*(\d{5,})", text, re.IGNORECASE)
            value = match.group(1) if match else None
        if value:
            invoice_numbers[filename] = value
            invoice_numbers[_canonical_filename_key(filename)] = value
    return invoice_numbers


def _collect_sources(
    hits: list[dict],
    query: str = "",
    min_source_score: float = DEFAULT_SOURCE_SCORE,
) -> list[dict]:
    seen = set()
    sources = []
    desired_field = _desired_field_for_query(query)
    line_item_query = _is_line_item_query(query)
    invoice_numbers = _invoice_numbers_by_filename(hits)
    for hit in hits:
        if _hit_score(hit) < min_source_score:
            continue
        meta = hit.get("metadata", {})
        field_name = str(meta.get("field_name", ""))
        chunk_type = str(meta.get("chunk_type", ""))
        if desired_field and field_name != desired_field:
            continue
        if line_item_query and chunk_type != "line_item":
            continue
        filename = meta.get("filename") or meta.get("file_name") or "unknown"
        canonical_file = _canonical_filename_key(filename)
        document_key = invoice_numbers.get(filename) or invoice_numbers.get(canonical_file) or canonical_file
        source_key = (
            document_key,
            meta.get("chunk_type"),
            meta.get("field_name"),
            meta.get("line_item_id"),
            meta.get("section"),
        )
        if source_key in seen:
            continue
        seen.add(source_key)
        sources.append(
            {
                "filename": filename,
                "document_label": f"invoice {document_key}" if str(document_key).isdigit() else filename,
                "filepath": meta.get("filepath", ""),
                "score": _hit_score(hit),
                "chunk_type": meta.get("chunk_type", ""),
                "field_name": meta.get("field_name", ""),
                "line_item_id": meta.get("line_item_id", ""),
                "section": meta.get("section", ""),
                "bbox": meta.get("bbox", ""),
                "page": meta.get("page", 1),
            }
        )
        if len(sources) >= 3:
            break
    if not sources and (desired_field or line_item_query):
        return _collect_sources(hits, query="", min_source_score=min_source_score)[:1]
    return sources


def _numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[,.]\d+)*", text))


def _deterministic_self_check(answer: str, hits: list[dict], fallback: str) -> tuple[bool, str]:
    stripped = answer.strip()
    if not stripped:
        return False, "empty_answer"
    if stripped == fallback:
        return True, "fallback"

    context = _build_context(hits)
    answer_numbers = _numbers_in(stripped)
    context_numbers = _numbers_in(context)
    unsupported_numbers = answer_numbers - context_numbers
    if unsupported_numbers:
        return False, f"unsupported_numbers:{sorted(unsupported_numbers)}"

    if "[source:" not in stripped and "Πηγή:" not in stripped:
        return False, "missing_citation"

    return True, "passed"


def _ollama_self_check(answer: str, hits: list[dict], fallback: str) -> tuple[bool, str]:
    if answer.strip() == fallback:
        return True, "fallback"

    context = _build_context(hits)
    judge_prompt = f"CONTEXT:\n{context}\n\nPROPOSED ANSWER:\n{answer}"
    raw = call_ollama(_JUDGE_SYSTEM_PROMPT, judge_prompt)
    if not raw:
        return True, "ollama_unavailable"

    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        result = json.loads(match.group()) if match else {}
    except Exception:
        return True, "ollama_invalid_json"

    status = str(result.get("status", "")).upper()
    score = float(result.get("score", 1.0) or 0.0)
    reason = str(result.get("reason", "ollama_checked"))
    if status == "REJECTED" and score < 0.5:
        return False, f"ollama_rejected:{reason}"
    return True, f"ollama_approved:{reason}"


def _call_gemini(prompt: str, conversation_history: list[dict], max_retries: int = 3) -> str:
    try:
        import google.generativeai as genai
        from google.api_core import exceptions
    except ModuleNotFoundError as exc:
        raise RuntimeError("Gemini dependency is not installed. Run: pip install google-generativeai") from exc

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        env_path = os.path.join(os.getcwd(), ".env")
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as env_file:
                for line in env_file:
                    if line.strip().startswith("GEMINI_API_KEY="):
                        api_key = line.strip().split("=", 1)[1]
                        break
    if api_key:
        genai.configure(api_key=api_key)

    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=_SYSTEM_PROMPT,
    )

    history = []
    for turn in conversation_history[-6:]:
        role = "user" if turn.get("role") == "user" else "model"
        content = str(turn.get("content", ""))
        if content:
            history.append({"role": role, "parts": [content]})

    chat = model.start_chat(history=history)
    retry_delay = 5
    last_error = ""

    for attempt in range(max_retries):
        try:
            response = chat.send_message(prompt)
            return response.text.strip()
        except (
            exceptions.ResourceExhausted,
            exceptions.ServiceUnavailable,
            exceptions.DeadlineExceeded,
            exceptions.InternalServerError,
        ) as exc:
            last_error = str(exc)
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (2**attempt))
            continue
        except Exception as exc:
            last_error = str(exc)
            break

    raise RuntimeError(last_error or "Gemini did not return an answer.")


def _extractive_answer(query: str, hits: list[dict], fallback: str) -> str:
    """Small deterministic fallback for terminal demos when the LLM is unavailable."""
    if not hits:
        return fallback

    query_l = query.lower()
    desired_field = ""
    if "total" in query_l or "συνολικ" in query_l:
        desired_field = "total_amount"
    elif "vat" in query_l or "φπα" in query_l:
        desired_field = "vat"
    elif "supplier" in query_l or "προμηθευ" in query_l:
        desired_field = "supplier_name"
    elif "invoice number" in query_l or "invoice no" in query_l or "αριθμ" in query_l:
        desired_field = "invoice_number"

    if desired_field:
        for hit in hits:
            meta = hit.get("metadata", {})
            if str(meta.get("field_name", "")).lower() == desired_field:
                return f"{hit.get('text', '')} {_citation_for_hit(hit)}"
        if desired_field == "total_amount":
            for hit in hits:
                text = str(hit.get("text", ""))
                if "total_amount" in text:
                    return f"{text} {_citation_for_hit(hit)}"

    for hit in hits:
        meta = hit.get("metadata", {})
        field_name = str(meta.get("field_name", "")).lower()
        text = str(hit.get("text", ""))
        if "total" in query_l and field_name == "total_amount":
            return f"{text} {_citation_for_hit(hit)}"
        if "vat" in query_l and field_name == "vat":
            return f"{text} {_citation_for_hit(hit)}"
        if ("supplier" in query_l or "προμηθευ" in query_l) and field_name == "supplier_name":
            return f"{text} {_citation_for_hit(hit)}"
        if ("invoice" in query_l or "τιμολογ" in query_l) and field_name == "invoice_number":
            return f"{text} {_citation_for_hit(hit)}"

    best = hits[0]
    return f"{best.get('text', '')} {_citation_for_hit(best)}"


def _extract_field_from_text(text: str, field_name: str) -> Optional[str]:
    for pattern in (
        rf"{re.escape(field_name)}\s*=\s*([^\n]+)",
        rf"{re.escape(field_name)}\s*:\s*([^\n]+)",
    ):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            value = re.split(r"\.\s*Supplier\s*:", value, maxsplit=1, flags=re.IGNORECASE)[0]
            return value.strip().rstrip(".")
    return None


def _best_hit_with_field(hits: list[dict], field_name: str) -> Optional[dict]:
    for hit in hits:
        if str(hit.get("metadata", {}).get("field_name", "")).lower() == field_name:
            return hit
    for hit in hits:
        if field_name in str(hit.get("text", "")).lower():
            return hit
    return None


def _format_money(value: str, currency: str = "") -> str:
    value = value.strip()
    if currency and currency not in value:
        return f"{value} {currency}".strip()
    return value


def _friendly_answer_from_hit(query: str, hit: dict, field_name: str, fallback: str) -> str:
    text = str(hit.get("text", ""))
    meta = hit.get("metadata", {})
    citation = _citation_for_hit(hit)
    filename = meta.get("filename") or meta.get("file_name") or "the document"
    document_label = _requested_document_label(query, filename)
    if document_label.lower().startswith("invoice "):
        citation = f"Πηγή: {document_label}"
    is_greek = _is_greek(query)
    value = _extract_field_from_text(text, field_name)
    if value is None and field_name == "total_amount":
        value = _extract_field_from_text(text, "total")
    if value is None:
        return fallback
    currency = str(meta.get("currency", "") or "")
    if field_name in {"total_amount", "vat", "subtotal"}:
        value = _format_money(value, currency)

    templates = {
        "total_amount": (
            f"Το συνολικό ποσό για το {document_label} είναι {value}. {citation}",
            f"The total amount for {document_label} is {value}. {citation}",
        ),
        "vat": (
            f"Το ΦΠΑ για το {document_label} είναι {value}. {citation}",
            f"The VAT for {document_label} is {value}. {citation}",
        ),
        "subtotal": (
            f"Το καθαρό ποσό για το {document_label} είναι {value}. {citation}",
            f"The subtotal for {document_label} is {value}. {citation}",
        ),
        "supplier_name": (
            f"Ο προμηθευτής στο {document_label} είναι {value}. {citation}",
            f"The supplier in {document_label} is {value}. {citation}",
        ),
        "invoice_number": (
            f"Ο αριθμός τιμολογίου είναι {value}. {citation}",
            f"The invoice number is {value}. {citation}",
        ),
        "issue_date": (
            f"Η ημερομηνία έκδοσης είναι {value}. {citation}",
            f"The issue date is {value}. {citation}",
        ),
    }
    if field_name in templates:
        return templates[field_name][0 if is_greek else 1]
    return f"{value}. {citation}"


def _friendly_line_item_answer(query: str, hit: dict) -> str:
    meta = hit.get("metadata", {})
    citation = _citation_for_hit(hit)
    description = meta.get("description") or "the requested line item"
    amount = meta.get("amount")
    currency = meta.get("currency") or ""
    if amount not in (None, "", 0):
        amount_text = _format_money(str(amount), str(currency))
        if _is_greek(query):
            return f"Ναι, υπάρχει χρέωση για {description}, με συνολικό ποσό {amount_text}. {citation}"
        return f"Yes, there is a charge for {description}, with a total amount of {amount_text}. {citation}"
    if _is_greek(query):
        return f"Ναι, βρέθηκε σχετική γραμμή για {description}. {citation}"
    return f"Yes, I found a matching line item for {description}. {citation}"


def _friendly_extractive_answer(query: str, hits: list[dict], fallback: str) -> str:
    if not hits:
        return fallback
    query_l = query.lower()
    desired_field = ""
    if "total" in query_l or "συνολικ" in query_l or "συνολ" in query_l:
        desired_field = "total_amount"
    elif "vat" in query_l or "φπα" in query_l:
        desired_field = "vat"
    elif "supplier" in query_l or "προμηθευ" in query_l:
        desired_field = "supplier_name"
    elif "date" in query_l or "ημερομην" in query_l:
        desired_field = "issue_date"
    elif "invoice number" in query_l or "invoice no" in query_l or "αριθμ" in query_l:
        desired_field = "invoice_number"

    if desired_field:
        hit = _best_hit_with_field(hits, desired_field)
        if hit:
            answer = _friendly_answer_from_hit(query, hit, desired_field, fallback)
            if answer != fallback:
                return answer

    if any(term in query_l for term in ["charge", "χρεω", "line item", "υπάρχει", "item"]):
        for hit in hits:
            if str(hit.get("metadata", {}).get("chunk_type", "")).lower() == "line_item":
                return _friendly_line_item_answer(query, hit)

    for hit in hits:
        field_name = str(hit.get("metadata", {}).get("field_name", "")).lower()
        if field_name:
            answer = _friendly_answer_from_hit(query, hit, field_name, fallback)
            if answer != fallback:
                return answer

    best = hits[0]
    if _is_greek(query):
        return f"Βρήκα σχετική πληροφορία στο έγγραφο: {best.get('text', '')} {_citation_for_hit(best)}"
    return f"I found this relevant information: {best.get('text', '')} {_citation_for_hit(best)}"


def answer_question(
    query: str,
    vector_store: VectorStore,
    client: Any = None,
    conversation_history: Optional[list[dict]] = None,
    filename_filter: Optional[str] = None,
    n_results: int = 6,
    min_score: float = DEFAULT_MIN_SCORE,
    metadata_filters: Optional[dict[str, Any]] = None,
    self_check: bool = True,
    use_llm: bool = True,
    use_ollama_judge: bool = False,
) -> dict:
    """
    Guarded RAG entry point.

    Returns:
        {
            "answer": str,
            "sources": list[dict],
            "hits": list[dict],
            "guardrail": dict,
            "prompt": str,
        }
    """
    conversation_history = conversation_history or []
    filters = dict(metadata_filters or {})
    fallback = _fallback_answer(query)
    if _is_out_of_scope_query(query):
        return {
            "answer": fallback,
            "sources": [],
            "hits": [],
            "guardrail": {
                "status": "blocked",
                "reason": "unsupported_question_type",
                "top_score": 0,
                "min_score": min_score,
            },
            "prompt": "",
        }

    contextual_query = _contextualize_query(query, conversation_history)
    retrieval_query = _expand_query_for_retrieval(contextual_query)
    hits = vector_store.search(
        retrieval_query,
        n_results=n_results,
        filename_filter=filename_filter,
        filters=filters or None,
    )
    lexical_hits = _lexical_hits_for_numeric_tokens(contextual_query, vector_store, limit=n_results)
    if lexical_hits:
        hits = _merge_ranked_hits(lexical_hits, hits, limit=max(n_results, len(lexical_hits)))

    top_score = max((_hit_score(hit) for hit in hits), default=0.0)
    eligible_hits = _filter_hits(hits, min_score=min_score)

    if not eligible_hits:
        return {
            "answer": fallback,
            "sources": [],
            "hits": hits,
            "guardrail": {
                "status": "blocked",
                "reason": "low_retrieval_score",
                "top_score": round(top_score, 4),
                "min_score": min_score,
            },
            "prompt": "",
        }

    prompt = _build_user_prompt(contextual_query, eligible_hits)

    try:
        answer = _call_gemini(prompt, conversation_history) if use_llm else _friendly_extractive_answer(contextual_query, eligible_hits, fallback)
        generation_mode = "gemini" if use_llm else "extractive"
        generation_error = ""
    except RuntimeError as exc:
        answer = _friendly_extractive_answer(contextual_query, eligible_hits, fallback)
        generation_mode = "extractive_fallback"
        generation_error = "llm_unavailable_fallback_used"

    check_ok = True
    check_reason = "skipped"
    if self_check:
        check_ok, check_reason = _deterministic_self_check(answer, eligible_hits, fallback)
        if check_ok and use_ollama_judge:
            check_ok, check_reason = _ollama_self_check(answer, eligible_hits, fallback)
        if not check_ok:
            answer = fallback

    sources = [] if answer == fallback else _collect_sources(eligible_hits, query=contextual_query)

    return {
        "answer": answer,
        "sources": sources,
        "hits": hits,
        "guardrail": {
            "status": "passed" if check_ok and answer != fallback else "blocked" if not check_ok else "fallback",
            "reason": check_reason,
            "top_score": round(top_score, 4),
            "min_score": min_score,
            "eligible_chunks": len(eligible_hits),
            "generation_mode": generation_mode,
            "generation_error": generation_error,
        },
        "prompt": prompt,
    }


def reconcile_with_bank_statement(
    invoice_amounts: list[str],
    invoice_filename: str,
    bank_df,
) -> dict:
    """
    Check if an invoice amount appears in a bank statement CSV.

    bank_df columns expected: date, description, amount, currency
    """
    results = []
    for amount_str in invoice_amounts:
        normalized = re.sub(r"[€$£EURUSDGBP\s]", "", amount_str)
        normalized = normalized.replace(",", ".")
        try:
            amount_val = float(normalized)
        except ValueError:
            continue

        if "amount" not in bank_df.columns:
            continue

        matches = bank_df[
            bank_df["amount"].apply(
                lambda x: abs(float(str(x).replace(",", ".")) - amount_val) < 0.01
                if str(x).replace(",", ".").replace("-", "").replace(".", "").isdigit()
                else False
            )
        ]
        results.append(
            {
                "invoice_amount": amount_str,
                "matched": not matches.empty,
                "bank_rows": matches.to_dict("records") if not matches.empty else [],
            }
        )

    return {
        "invoice_filename": invoice_filename,
        "reconciliation": results,
        "all_matched": all(r["matched"] for r in results) if results else False,
    }
