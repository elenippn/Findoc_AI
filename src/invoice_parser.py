import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("β‚¬", " EUR ")
    text = text.replace("\t", " ")
    text = re.sub(r"[ ]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def blocks_to_text(blocks: List[Dict[str, Any]]) -> str:
    """Convert OCR blocks to reading-order text."""
    ordered = sorted(
        blocks,
        key=lambda b: (
            b.get("page", 1),
            (b.get("bbox") or [0, 0, 0, 0])[1],
            (b.get("bbox") or [0, 0, 0, 0])[0],
        ),
    )
    return "\n".join(str(block.get("text", "")).strip() for block in ordered if block.get("text"))


def parse_amount(value: str) -> Optional[float]:
    if not value:
        return None
    for token in ("EUR", "USD", "GBP", "β‚¬", "$", "£", "Β£"):
        value = value.replace(token, "")
    value = value.strip()
    value = re.sub(r"(?<=\d)\s+(?=\d)", "", value)
    if "," in value and "." in value:
        value = value.replace(",", "")
    elif "," in value and "." not in value:
        value = value.replace(",", ".")
    value = re.sub(r"[^0-9.]", "", value)
    try:
        return float(value)
    except ValueError:
        return None


def normalize_date(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if re.match(r"\d{4}-\d{2}-\d{2}$", value):
        return value
    match = re.match(r"(\d{2})[/-](\d{2})[/-](\d{4})$", value)
    if not match:
        return value
    first, second, year = [int(part) for part in match.groups()]
    if first > 12:
        day, month = first, second
    elif second > 12:
        month, day = first, second
    else:
        month, day = first, second
    return f"{year:04d}-{month:02d}-{day:02d}"


def extract_invoice_number(text: str) -> Optional[str]:
    patterns = [
        r"Invoice\s*#\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"Invoice\s*No\.?\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"Invoice\s*no\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"Invoice\s*Number\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"Receipt\s*#\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"(REC[-\s]?\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def extract_date(text: str) -> Optional[str]:
    patterns = [
        r"Date\s*[:\-]?\s*(\d{4}-\d{2}-\d{2})",
        r"Date\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})",
        r"Date\s*[:\-]?\s*(\d{2}-\d{2}-\d{4})",
        r"Date\s+of\s+issue\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def extract_due_date(text: str) -> Optional[str]:
    patterns = [
        r"Due\s*Date\s*[:\-]?\s*(\d{4}-\d{2}-\d{2})",
        r"Due\s*Date\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})",
        r"Due\s*Date\s*[:\-]?\s*(\d{2}-\d{2}-\d{4})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return normalize_date(match.group(1))
    return None


def extract_supplier(text: str) -> Optional[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        if re.match(r"^From\s*:?", line, re.IGNORECASE):
            cleaned = re.sub(r"^From\s*:?\s*", "", line, flags=re.IGNORECASE)
            if cleaned:
                return cleaned
            if i + 1 < len(lines):
                return lines[i + 1]

    for i, line in enumerate(lines):
        if re.search(r"\bSeller\s*:?\s*Client\s*:?", line, re.IGNORECASE) and i + 1 < len(lines):
            candidate = lines[i + 1]
            suffix = r"(?:LLC|PLC|Ltd|Inc|Corp|Corporation|Company|Sons|Lee|Johnston)"
            match = re.match(rf"(.+?\b{suffix}\b)", candidate, re.IGNORECASE)
            return (match.group(1) if match else candidate).strip()

    for line in lines[:5]:
        if not re.search(r"invoice|receipt|date|total", line, re.IGNORECASE):
            return line
    return None


def extract_currency(text: str) -> Optional[str]:
    if "β‚¬" in text or "EUR" in text.upper():
        return "EUR"
    if "$" in text or "USD" in text.upper():
        return "USD"
    if "GBP" in text.upper() or "Β£" in text or "£" in text:
        return "GBP"
    return None


def extract_tax_ids(text: str) -> Dict[str, Optional[str]]:
    patterns = [
        r"Tax\s*Id\s*[:\-]?\s*([0-9]{2,3}-[0-9]{2,3}-[0-9]{3,4})",
        r"VAT\s*ID\s*[:\-]?\s*([A-Z0-9\-]+)",
        r"ΑΦΜ\s*[:\-]?\s*([0-9]{9}|[0-9\-]+)",
        r"AFM\s*[:\-]?\s*([0-9]{9}|[0-9\-]+)",
    ]
    values: List[str] = []
    for pattern in patterns:
        for match in re.findall(pattern, text, re.IGNORECASE):
            value = str(match).strip()
            if value and value not in values:
                values.append(value)

    return {
        "seller_tax_id": values[0] if len(values) >= 1 else None,
        "client_tax_id": values[1] if len(values) >= 2 else None,
    }


def extract_labeled_amount(text: str, labels: List[str]) -> Optional[float]:
    for label in labels:
        pattern = rf"{label}\s*[:\-]?\s*(?:EUR|USD|GBP|β‚¬|\$|£|Β£)?\s*([0-9][0-9,\.\s]*)"
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return parse_amount(matches[-1])
    return None


def extract_summary_amount(text: str, index: int) -> Optional[float]:
    pattern = r"Total\s+\$?\s*([0-9][0-9,\.\s]*)\s+\$?\s*([0-9][0-9,\.\s]*)\s+\$?\s*([0-9][0-9,\.\s]*)"
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None
    return parse_amount(match.group(index))


def extract_subtotal(text: str) -> Optional[float]:
    return extract_summary_amount(text, 1) or extract_labeled_amount(text, ["Subtotal", "Sub Total", "Net Amount"])


def extract_vat(text: str) -> Optional[float]:
    return extract_summary_amount(text, 2) or extract_labeled_amount(text, ["VAT", "Tax"])


def extract_total(text: str) -> Optional[float]:
    return extract_summary_amount(text, 3) or extract_labeled_amount(text, ["Grand Total", "Amount Due", "TOTAL", "Total"])


def extract_line_items(text: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pattern = re.compile(
        r"^(?:\d+[\.:]|[A-Z]\b|ae\b)\s*(?P<description>.+?)\s+"
        r"(?P<quantity>\d+(?:[,.]\d+)?)\s+each\s+"
        r"(?P<unit_price>[0-9][0-9,.\s]*)\s+"
        r"(?P<net>[0-9][0-9,.\s]*)\s+"
        r"(?P<vat_rate>\d{1,2})%\s+"
        r"(?P<gross>[0-9][0-9,.\s]*)",
        re.IGNORECASE,
    )
    for line in lines:
        if re.search(r"subtotal|vat \[%\]|tax|total|invoice|date|from|payment|summary|items|description", line, re.IGNORECASE):
            continue
        match = pattern.search(line)
        if not match:
            continue
        items.append(
            {
                "description": match.group("description").strip(" []|"),
                "quantity": parse_amount(match.group("quantity")),
                "unit_price": parse_amount(match.group("unit_price")),
                "net_amount": parse_amount(match.group("net")),
                "vat_rate": parse_amount(match.group("vat_rate")),
                "amount": parse_amount(match.group("gross")),
            }
        )
    return items


def parse_invoice(text: str, filename: Optional[str] = None) -> Dict[str, Any]:
    cleaned_text = clean_text(text)
    tax_ids = extract_tax_ids(cleaned_text)
    return {
        "document_type": "invoice_or_receipt",
        "supplier": extract_supplier(cleaned_text),
        "seller_tax_id": tax_ids["seller_tax_id"],
        "client_tax_id": tax_ids["client_tax_id"],
        "invoice_number": extract_invoice_number(cleaned_text),
        "date": normalize_date(extract_date(cleaned_text)),
        "due_date": extract_due_date(cleaned_text),
        "currency": extract_currency(cleaned_text),
        "subtotal": extract_subtotal(cleaned_text),
        "vat": extract_vat(cleaned_text),
        "total": extract_total(cleaned_text),
        "line_items": extract_line_items(cleaned_text),
        "source": {"filename": filename},
        "raw_text": cleaned_text,
    }


def parse_invoice_for_rag(
    text: str,
    filepath: str,
    filename: Optional[str] = None,
    document_id: Optional[str] = None,
) -> Dict[str, Any]:
    if filename is None:
        filename = Path(filepath).name
    if document_id is None:
        document_id = hashlib.md5(filepath.encode("utf-8")).hexdigest()[:12]

    cleaned_text = clean_text(text)
    parsed = parse_invoice(cleaned_text, filename)
    fields: Dict[str, Dict[str, Any]] = {}

    field_map = {
        "supplier_name": ("supplier", {}),
        "seller_tax_id": ("seller_tax_id", {}),
        "client_tax_id": ("client_tax_id", {}),
        "invoice_number": ("invoice_number", {}),
        "issue_date": ("date", {}),
        "due_date": ("due_date", {}),
        "subtotal": ("subtotal", {"currency": parsed.get("currency", "")}),
        "vat": ("vat", {"currency": parsed.get("currency", "")}),
        "total_amount": ("total", {"currency": parsed.get("currency", "")}),
    }
    for field_name, (parsed_key, extra) in field_map.items():
        value = parsed.get(parsed_key)
        if value is None:
            continue
        fields[field_name] = {
            "value": value,
            "page": 1,
            "bbox": None,
            "confidence": 0.9,
            **extra,
        }

    line_items = []
    for idx, item in enumerate(parsed.get("line_items", []), 1):
        line_items.append(
            {
                "item_id": f"li_{idx:03d}",
                "description": item.get("description"),
                "quantity": item.get("quantity"),
                "unit_price": item.get("unit_price"),
                "net_amount": item.get("net_amount"),
                "vat_rate": item.get("vat_rate"),
                "total": item.get("amount"),
                "currency": parsed.get("currency", ""),
                "page": 1,
                "bbox": None,
                "confidence": 0.9,
            }
        )

    return {
        "document_id": document_id,
        "file_name": filename,
        "document_type": "invoice",
        "pages": [{"page_number": 1, "width": None, "height": None, "ocr_blocks": []}],
        "fields": fields,
        "line_items": line_items,
        "raw_text": cleaned_text,
    }


def _field_from_blocks(blocks: List[Dict[str, Any]], pattern: str) -> Dict[str, Any]:
    for block in blocks:
        if re.search(pattern, str(block.get("text", "")), re.IGNORECASE):
            return {
                "page": block.get("page", 1),
                "bbox": block.get("bbox"),
                "confidence": block.get("confidence"),
            }
    return {"page": 1, "bbox": None, "confidence": None}


def parse_ocr_document(entry: Dict[str, Any]) -> Dict[str, Any]:
    filename = entry.get("image") or entry.get("filename") or "ocr_document"
    blocks = entry.get("data") or entry.get("ocr_blocks") or []
    raw_text = blocks_to_text(blocks)
    document = parse_invoice_for_rag(
        raw_text,
        filepath=filename,
        filename=filename,
        document_id=hashlib.md5(filename.encode("utf-8")).hexdigest()[:12],
    )
    document["pages"][0]["ocr_blocks"] = blocks

    field_patterns = {
        "supplier_name": r"Seller|From",
        "seller_tax_id": r"Tax\s*Id|VAT\s*ID|ΑΦΜ|AFM",
        "client_tax_id": r"Tax\s*Id|VAT\s*ID|ΑΦΜ|AFM",
        "invoice_number": r"Invoice\s*(no|#|number)",
        "issue_date": r"Date",
        "subtotal": r"Net worth|Subtotal|Total",
        "vat": r"VAT|Total",
        "total_amount": r"Total",
    }
    for field_name, pattern in field_patterns.items():
        if field_name in document["fields"]:
            document["fields"][field_name].update(_field_from_blocks(blocks, pattern))

    line_blocks = [
        block
        for block in blocks
        if re.match(r"^(?:\d+[\.:]|[A-Z]\b|ae\b)\s", str(block.get("text", "")), re.IGNORECASE)
        and re.search(r"\d+(?:[,.]\d+)?\s+each", str(block.get("text", "")), re.IGNORECASE)
    ]
    for item, block in zip(document["line_items"], line_blocks):
        item["page"] = block.get("page", 1)
        item["bbox"] = block.get("bbox")
        item["confidence"] = block.get("confidence")

    return document


def load_ocr_documents(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        payload = payload.get("documents", [payload])
    return [parse_ocr_document(entry) for entry in payload]


def build_rag_chunks(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    doc_id = document["document_id"]
    filename = document["file_name"]
    supplier = document.get("fields", {}).get("supplier_name", {}).get("value") or ""
    base_metadata = {
        "document_id": doc_id,
        "filename": filename,
        "file_name": filename,
        "document_type": document.get("document_type", "invoice"),
        "supplier_name": supplier,
    }

    for field_name, field_data in document.get("fields", {}).items():
        value = field_data.get("value")
        if value in (None, ""):
            continue
        currency = field_data.get("currency") or ""
        text = f"{filename}: {field_name} = {value} {currency}".strip()
        if supplier:
            text += f". Supplier: {supplier}."
        metadata = {
            **base_metadata,
            "chunk_type": "field",
            "field_name": field_name,
            "page": field_data.get("page") or 1,
            "bbox": json.dumps(field_data.get("bbox")) if field_data.get("bbox") else "",
            "confidence": field_data.get("confidence") or 0,
        }
        chunks.append({"id": f"{doc_id}_field_{field_name}", "text": text, "metadata": metadata})

    summary_lines = [f"Document: {filename}", f"Supplier: {supplier or 'unknown'}"]
    for key in ("invoice_number", "seller_tax_id", "client_tax_id", "issue_date", "subtotal", "vat", "total_amount"):
        value = document.get("fields", {}).get(key, {}).get("value")
        if value is not None:
            summary_lines.append(f"{key}: {value}")
    chunks.append(
        {
            "id": f"{doc_id}_section_summary",
            "text": "\n".join(summary_lines),
            "metadata": {**base_metadata, "chunk_type": "section", "section": "summary"},
        }
    )

    if document.get("raw_text"):
        chunks.append(
            {
                "id": f"{doc_id}_section_ocr",
                "text": document["raw_text"],
                "metadata": {**base_metadata, "chunk_type": "section", "section": "raw_ocr"},
            }
        )

    for item in document.get("line_items", []):
        description = item.get("description") or ""
        amount = item.get("total")
        currency = item.get("currency") or ""
        text = (
            f"{filename}: line item {description}, quantity {item.get('quantity')}, "
            f"unit price {item.get('unit_price')}, net {item.get('net_amount')}, "
            f"total {amount} {currency}."
        )
        metadata = {
            **base_metadata,
            "chunk_type": "line_item",
            "line_item_id": item.get("item_id") or "",
            "description": description,
            "amount": amount or 0,
            "currency": currency,
            "page": item.get("page") or 1,
            "bbox": json.dumps(item.get("bbox")) if item.get("bbox") else "",
            "confidence": item.get("confidence") or 0,
        }
        chunks.append({"id": f"{doc_id}_line_item_{item.get('item_id')}", "text": text, "metadata": metadata})

    return chunks


def ingest_ocr_to_chroma(ocr_path: str, persist_dir: str = "vector_store") -> Dict[str, Any]:
    try:
        from src.embedder import VectorStore
    except ModuleNotFoundError:
        from embedder import VectorStore

    documents = load_ocr_documents(ocr_path)
    chunks: List[Dict[str, Any]] = []
    for document in documents:
        chunks.extend(build_rag_chunks(document))

    store = VectorStore(persist_dir=persist_dir)
    added = store.add_chunks(chunks)
    return {
        "documents": documents,
        "chunk_count": len(chunks),
        "added_count": added,
        "store_count": store.count(),
    }


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(description="Parse OCR JSON into structured invoices and optional Chroma chunks.")
    parser.add_argument("ocr_json", nargs="?", help="Path to OCR JSON produced by ocr_tool/scanner.py")
    parser.add_argument("--persist-dir", default="vector_store", help="ChromaDB persist directory")
    parser.add_argument("--ingest", action="store_true", help="Create embeddings and add chunks to ChromaDB")
    parser.add_argument("--output", help="Optional path to write structured invoice JSON")
    args = parser.parse_args()

    if args.ocr_json:
        if args.ingest:
            result = ingest_ocr_to_chroma(args.ocr_json, args.persist_dir)
            documents = result["documents"]
            print(
                json.dumps(
                    {
                        "documents_parsed": len(documents),
                        "chunks_built": result["chunk_count"],
                        "chunks_added": result["added_count"],
                        "vector_store_count": result["store_count"],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            documents = load_ocr_documents(args.ocr_json)
            print(json.dumps(documents, indent=2, ensure_ascii=False))

        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(documents, f, indent=2, ensure_ascii=False)
        return

    sample_text = """
    From: TechCorp Solutions S.A.
    Invoice #: TC-2024-003
    Date: 2024-01-15
    Due Date: 2024-02-14

    Software Development Services 10 EUR 80.00 EUR 800.00
    UI/UX Design 5 EUR 70.00 EUR 350.00
    Cloud Hosting (monthly) 1 EUR 800.00 EUR 800.00
    Technical Support 8 EUR 45.00 EUR 360.00

    Subtotal: EUR 2,310.00
    VAT (24%): EUR 554.40
    TOTAL: EUR 2,864.40
    """
    result = parse_invoice(sample_text, filename="TechCorp_Invoice_03.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
