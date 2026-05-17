def build_chunks(document: dict) -> list[dict]:
    chunks = []

    doc_id = document["document_id"]
    file_name = document["file_name"]
    doc_type = document["document_type"]

    fields = document.get("fields", {})
    supplier = fields.get("supplier_name", {}).get("value")

    for field_name, field_data in fields.items():
        value = field_data.get("value")
        currency = field_data.get("currency", "")

        text = (
            f"In document {file_name}, "
            f"the field {field_name} is {value} {currency}. "
        )

        if supplier:
            text += f"The supplier is {supplier}."

        chunks.append({
            "chunk_id": f"{doc_id}_field_{field_name}",
            "chunk_type": "field",
            "text": text,
            "metadata": {
                "document_id": doc_id,
                "file_name": file_name,
                "document_type": doc_type,
                "supplier_name": supplier,
                "field_name": field_name,
                "page": field_data.get("page"),
                "bbox": field_data.get("bbox"),
                "confidence": field_data.get("confidence")
            }
        })

    for item in document.get("line_items", []):
        description = item.get("description")
        total = item.get("total")
        currency = item.get("currency")

        text = (
            f"In document {file_name}, supplier {supplier}, "
            f"there is a line item '{description}' "
            f"with total {total} {currency}."
        )

        chunks.append({
            "chunk_id": f"{doc_id}_line_item_{item.get('item_id')}",
            "chunk_type": "line_item",
            "text": text,
            "metadata": {
                "document_id": doc_id,
                "file_name": file_name,
                "document_type": doc_type,
                "supplier_name": supplier,
                "description": description,
                "amount": total,
                "currency": currency,
                "page": item.get("page"),
                "bbox": item.get("bbox"),
                "confidence": item.get("confidence")
            }
        })

    if document.get("raw_text"):
        chunks.append({
            "chunk_id": f"{doc_id}_raw_text",
            "chunk_type": "raw_text",
            "text": document["raw_text"],
            "metadata": {
                "document_id": doc_id,
                "file_name": file_name,
                "document_type": doc_type,
                "supplier_name": supplier
            }
        })

    return chunks
