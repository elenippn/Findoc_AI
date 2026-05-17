from __future__ import annotations

import json
import hashlib
import os
import re
import sys
import tempfile
from ast import literal_eval
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.embedder import VectorStore
from src.rag_agent import answer_question


VECTOR_STORE_PATH = ROOT_DIR / "vector_store"
PARSED_INVOICES_PATH = ROOT_DIR / "data" / "parsed_invoices.json"
DOCUMENTS_DIR = ROOT_DIR / "data" / "documents"
LOCAL_UPLOADS_DIR = ROOT_DIR / "local_uploads"
CRYSTAL_PHOTOS_DIR = ROOT_DIR / "crystal_photos"
EVIDENCE_DIR = ROOT_DIR / "generated" / "evidence"


def _store() -> VectorStore:
    return VectorStore(persist_dir=str(VECTOR_STORE_PATH))


def _suffix_for(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix or ".bin"


def _safe_filename(filename: str) -> str:
    return Path(filename).name.replace("/", "_").replace("\\", "_")


def _parse_bbox(value: Any) -> list[int] | None:
    if not value:
        return None
    if isinstance(value, list) and len(value) == 4:
        return [int(float(v)) for v in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            try:
                parsed = literal_eval(value)
            except Exception:
                return None
        if isinstance(parsed, list) and len(parsed) == 4:
            return [int(float(v)) for v in parsed]
    return None


def _find_document_image(filename: str, filepath: str = "") -> Path | None:
    candidates = []
    if filepath:
        candidates.append(Path(filepath))
    for directory in (DOCUMENTS_DIR, LOCAL_UPLOADS_DIR, CRYSTAL_PHOTOS_DIR):
        candidates.append(directory / filename)

    normalized_stem = Path(filename).stem.replace(" ", "").lower()
    for directory in (DOCUMENTS_DIR, LOCAL_UPLOADS_DIR, CRYSTAL_PHOTOS_DIR):
        if directory.exists():
            for path in directory.iterdir():
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                candidate_stem = path.stem.replace(" ", "").lower()
                if candidate_stem == normalized_stem or candidate_stem.startswith(normalized_stem):
                    candidates.append(path)

    for candidate in candidates:
        if candidate.exists() and candidate.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return candidate
    return None


def _attach_evidence_preview(source: dict) -> dict:
    bbox = _parse_bbox(source.get("bbox"))
    image_path = _find_document_image(source.get("filename", ""), source.get("filepath", ""))
    if not bbox or image_path is None:
        return source

    try:
        from PIL import Image, ImageDraw
    except ModuleNotFoundError:
        return source

    try:
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        x1, y1, x2, y2 = bbox
        x1, x2 = sorted((max(0, x1), min(width, x2)))
        y1, y2 = sorted((max(0, y1), min(height, y2)))
        if x2 <= x1 or y2 <= y1:
            return source

        pad_x = max(40, int((x2 - x1) * 0.25))
        pad_y = max(40, int((y2 - y1) * 2.5))
        crop_box = (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(width, x2 + pad_x),
            min(height, y2 + pad_y),
        )
        crop = image.crop(crop_box)
        draw = ImageDraw.Draw(crop)
        rel_box = (x1 - crop_box[0], y1 - crop_box[1], x2 - crop_box[0], y2 - crop_box[1])
        for offset in range(4):
            draw.rectangle(
                (rel_box[0] - offset, rel_box[1] - offset, rel_box[2] + offset, rel_box[3] + offset),
                outline=(16, 185, 129),
            )

        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        digest = hashlib.md5(f"{source.get('filename')}:{source.get('field_name')}:{source.get('line_item_id')}:{bbox}".encode("utf-8")).hexdigest()[:12]
        out_path = EVIDENCE_DIR / f"{digest}.jpg"
        crop.save(out_path, format="JPEG", quality=88)
        source["evidence_image_url"] = f"/evidence/{out_path.name}"
    except Exception:
        return source
    return source


def _attach_evidence_previews(sources: list[dict]) -> list[dict]:
    return [_attach_evidence_preview(dict(source)) for source in sources]


async def process_and_store_document(file_bytes: bytes, filename: str) -> dict:
    """OCR/process an uploaded document and add its chunks to the shared Chroma vector_store."""
    try:
        from src.document_processor import process_document
    except ModuleNotFoundError as exc:
        missing = exc.name or "OCR dependency"
        raise RuntimeError(
            f"Upload OCR is unavailable because '{missing}' is not installed. "
            "Existing indexed documents can still be queried."
        ) from exc

    safe_name = _safe_filename(filename)
    upload_dir = ROOT_DIR / "local_uploads"
    upload_dir.mkdir(exist_ok=True)
    saved_path = upload_dir / safe_name
    saved_path.write_bytes(file_bytes)

    with tempfile.NamedTemporaryFile(delete=False, suffix=_suffix_for(safe_name)) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        chunks = process_document(tmp_path, None)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    for chunk in chunks:
        metadata = chunk.setdefault("metadata", {})
        metadata["filename"] = safe_name
        metadata["filepath"] = str(saved_path)
        stable_id = hashlib.md5(safe_name.encode("utf-8")).hexdigest()[:12]
        chunk["id"] = f"{stable_id}_{metadata.get('chunk_index', 0)}"

    added = _store().add_chunks(chunks)
    return {
        "message": f"Processed {safe_name}",
        "filename": safe_name,
        "chunks_added": added,
        "total_chunks": _store().count(),
    }


async def chat_with_local_ai(query: str, history: List[Dict[str, Any]]) -> dict:
    """Use the shared guarded RAG agent. It falls back safely if Gemini is unavailable."""
    result = answer_question(
        query=query,
        vector_store=_store(),
        client=None,
        conversation_history=history,
        n_results=6,
        use_llm=True,
        self_check=True,
    )
    return {
        "answer": result["answer"],
        "sources": _attach_evidence_previews(result["sources"]),
        "hits": [
            {
                "text": hit.get("text", ""),
                "score": hit.get("score", 0),
                "metadata": hit.get("metadata", {}),
            }
            for hit in result["hits"][:6]
        ],
        "guardrail": result["guardrail"],
    }


def get_all_documents() -> list[dict]:
    """List documents known to the shared vector store."""
    store = _store()
    filenames = store.list_documents()
    docs = []
    now = datetime.now().isoformat()
    for index, filename in enumerate(filenames, 1):
        docs.append(
            {
                "id": index,
                "filename": filename,
                "created_at": now,
            }
        )
    return docs


def _load_invoice_totals() -> list[dict]:
    if PARSED_INVOICES_PATH.exists():
        with PARSED_INVOICES_PATH.open("r", encoding="utf-8") as f:
            invoices = json.load(f)
        totals = []
        for invoice in invoices:
            fields = invoice.get("fields", {})
            total = fields.get("total_amount", {}).get("value")
            if total is None:
                continue
            totals.append(
                {
                    "filename": invoice.get("file_name", "unknown"),
                    "amount": float(total),
                    "currency": fields.get("total_amount", {}).get("currency", ""),
                }
            )
        if totals:
            return totals

    store = _store()
    results = store.collection.get(
        where={"field_name": "total_amount"},
        include=["documents", "metadatas"],
    )
    totals = []
    for text, meta in zip(results.get("documents", []), results.get("metadatas", [])):
        match = re.search(r"total_amount\s*=\s*([0-9]+(?:[.,][0-9]+)?)", text)
        if not match:
            continue
        totals.append(
            {
                "filename": meta.get("filename", "unknown"),
                "amount": float(match.group(1).replace(",", ".")),
                "currency": meta.get("currency", ""),
            }
        )
    return totals


def reconcile_logic(invoice_data: List[Dict[str, Any]], bank_data: List[Dict[str, Any]]) -> list[dict]:
    results = []
    for invoice in invoice_data:
        amount = float(invoice.get("amount", 0))
        status = "Pending"
        matched_transaction = None
        for bank_row in bank_data:
            raw_amount = str(bank_row.get("amount", "0"))
            normalized = re.sub(r"[€$£,\s]", "", raw_amount)
            try:
                bank_amount = float(normalized)
            except ValueError:
                continue
            if abs(abs(bank_amount) - amount) < 0.01:
                status = "Paid"
                matched_transaction = bank_row
                break
        results.append(
            {
                "invoice": invoice.get("filename"),
                "amount": amount,
                "currency": invoice.get("currency", ""),
                "status": status,
                "matched_transaction": matched_transaction,
            }
        )
    return results


def reconcile_with_bank_rows(bank_rows: list[dict]) -> list[dict]:
    return reconcile_logic(_load_invoice_totals(), bank_rows)


def reconcile_with_sample_bank_statement() -> list[dict]:
    sample_path = ROOT_DIR / "data" / "sample_bank_statement.csv"
    if not sample_path.exists():
        return []
    import csv

    with sample_path.open("r", encoding="utf-8-sig", newline="") as f:
        return reconcile_with_bank_rows(list(csv.DictReader(f)))
