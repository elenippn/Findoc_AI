"""
Document ingestion pipeline: Ultra-Heavy Multi-Strategy OCR.
Follows expert guidelines: Resize Ensemble (2x, 3x, 4x), CLAHE, Deskew, and Forensic AI.
"""

import hashlib
import re
import os
import time
from pathlib import Path
from typing import Any, Optional, List

import cv2
import numpy as np
import pdfplumber
import pytesseract
from PIL import Image


def _deskew(cv_img: Any) -> Any:
    """Correct rotation using contour detection for higher precision."""
    try:
        # Find all "ink" pixels
        coords = np.column_stack(np.where(cv_img > 0))
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        (h, w) = cv_img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(cv_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated
    except Exception:
        return cv_img


def _heavy_preprocessing(image: Image.Image, scale: float = 3.0) -> List[Any]:
    """
    Ultra-heavy preprocessing ensemble. 
    Returns a list of differently processed images for voting.
    """
    # 1. Base Setup
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    img_cv = cv2.resize(img_cv, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # 2. Illumination Correction (CLAHE) - Essential for receipts
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    # 3. Denoising
    denoised = cv2.fastNlMeansDenoising(gray_clahe, None, 10, 7, 21)

    # Strategy 1: Adaptive Gaussian (Shadow Resilient)
    thresh1 = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # Strategy 2: Otsu + Morphological Dilation (Bolder characters)
    _, thresh2 = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((2, 2), np.uint8)
    thresh2 = cv2.erode(thresh2, kernel, iterations=1) # Erode on binary background thickens black text

    # Strategy 3: Sharpened Grayscale (Fine detail)
    kernel_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(gray_clahe, -1, kernel_sharp)

    return [thresh1, thresh2, sharpened]


def _clean_ocr_noise(text: str) -> str:
    """Intelligent filter to strip OCR junk."""
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        line = line.strip()
        if len(line) < 2: continue
        # Filter lines with too many symbols relative to alphanumeric
        alnum = sum(1 for c in line if c.isalnum())
        if alnum < (len(line) / 3): continue
        cleaned.append(line)
    return "\n".join(cleaned)


def _extract_with_tesseract(image: Image.Image) -> str:
    """Ultra-Heavy Multi-Resolution voting logic."""
    
    # Identify languages
    try:
        langs = pytesseract.get_languages()
        lang_str = "eng+ell" if "ell" in langs else "eng"
    except Exception:
        lang_str = "eng"

    results = []
    
    # Run heavy processing at two scales (3x and 2x) for ensemble
    for scale in [3.0, 2.0]:
        processed_variants = _heavy_preprocessing(image, scale=scale)
        for idx, proc_img in enumerate(processed_variants):
            # Try both standard and financial whitelist for each image
            # Standard Pass
            res_std = pytesseract.image_to_string(proc_img, lang=lang_str, config='--oem 3 --psm 6').strip()
            if len(res_std) > 10: results.append(res_std)
            
            # Numeric Whitelist Pass (Financial focus)
            res_num = pytesseract.image_to_string(
                proc_img, lang=lang_str, 
                config='--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.,€$£EURUSD'
            ).strip()
            if len(res_num) > 5: results.append(res_num)

    if not results:
        # Final fallback: pure grayscale no bells or whistles
        gray = image.convert("L")
        return pytesseract.image_to_string(gray, lang=lang_str, config='--oem 3 --psm 3').strip()

    # Combine results: we want to preserve ALL signal. 
    # Duplicate lines will be merged by the AI agent later.
    combined_raw = "\n--- VARIANT ---\n".join(results)
    
    # We clean the noise but keep all variants so the AI Refinement agent can 'vote'
    return _clean_ocr_noise(combined_raw)


def refine_ocr_with_ai(raw_text: str) -> str:
    """
    Forensic Financial AI Auditor.
    Specially tuned to handle the multi-variant 'Heavy' OCR output.
    """
    import google.generativeai as genai
    
    if not raw_text.strip():
        return "No text to refine."

    prompt = f"""You are a Senior Forensic Document Auditor. 
You have been provided with MULTIPLE OCR EXTRACTION VARIANTS of the same financial document.

Your mission is to perform an ENSEMBLE AUDIT:
1. Compare all variants (separated by --- VARIANT ---).
2. CROSS-VERIFY every number. If one variant says '10.50' and another '10.S0', use '10.50'.
3. ACCURACY IS EVERYTHING: Look for Vendor Name, Date, VAT ID, Line Items, and TOTAL AMOUNT.
4. DECIMAL PLACES: Ensure monetary values have 2 decimal places.
5. CLEANUP: Ignore random symbols and "mojibake".
6. RECONSTRUCT: Provide a single, perfect, and beautifully formatted reconstruction of the receipt.

INPUT VARIANTS:
---
{raw_text}
---

PERFECTED AUDIT RESULT:"""

    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"AI Audit Error: {str(e)}\n\nRaw Text:\n{raw_text}"


# --- Utility Functions ---

def _chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    if not text: return []
    if len(text) <= chunk_size: return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:].strip())
            break
        bp = text.rfind("\n", start + chunk_size // 2, end)
        if bp == -1: bp = text.rfind(". ", start + chunk_size // 2, end)
        if bp != -1 and bp > start: end = bp + 1
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c]

def _doc_id(filepath: str) -> str:
    return hashlib.md5(filepath.encode()).hexdigest()[:8]

def process_pdf(filepath: str, client: Any = None) -> list[dict]:
    filename = Path(filepath).name
    chunks_out = []
    try:
        import fitz
        doc = fitz.open(filepath)
        all_text_parts = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text").strip()
            if len(text) < 50:
                mat = fitz.Matrix(3.0, 3.0)
                pix = page.get_pixmap(matrix=mat)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = _extract_with_tesseract(img)
            if text: all_text_parts.append(f"[Page {page_num+1}]\n{text}")
        doc.close()
        full_text = "\n\n".join(all_text_parts)
    except Exception:
        full_text_parts = []
        with pdfplumber.open(filepath) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip(): full_text_parts.append(f"[Page {i+1}]\n{text}")
        full_text = "\n\n".join(full_text_parts)
    base_id = _doc_id(filepath)
    raw_chunks = _chunk_text(full_text)
    for idx, chunk in enumerate(raw_chunks):
        chunks_out.append({"id": f"{base_id}_c{idx}", "text": chunk, "metadata": {"filename": filename, "filepath": filepath, "doc_type": "pdf", "chunk_index": idx, "total_chunks": len(raw_chunks)}})
    return chunks_out

def process_image(filepath: str, client: Any = None) -> list[dict]:
    filename = Path(filepath).name
    img = Image.open(filepath)
    text = _extract_with_tesseract(img)
    base_id = _doc_id(filepath)
    raw_chunks = _chunk_text(text)
    chunks_out = []
    for idx, chunk in enumerate(raw_chunks):
        chunks_out.append({"id": f"{base_id}_c{idx}", "text": chunk, "metadata": {"filename": filename, "filepath": filepath, "doc_type": "image", "chunk_index": idx, "total_chunks": len(raw_chunks)}})
    return chunks_out

def process_document(filepath: str, client: Any = None) -> list[dict]:
    ext = Path(filepath).suffix.lower()
    if ext == ".pdf": return process_pdf(filepath, client)
    elif ext in {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}: return process_image(filepath, client)
    else: raise ValueError(f"Unsupported: {ext}")

def _extract_sectional_tesseract(image: Image.Image) -> dict[str, str]:
    w, h = image.size
    regions = {"Full": (0, 0, w, h), "Top": (0, 0, w, h // 4), "Mid": (0, h // 4, w, 3 * h // 4), "Bot": (0, 3 * h // 4, w, h)}
    results = {}
    for name, coords in regions.items():
        cropped = image.crop(coords)
        results[name] = _extract_with_tesseract(cropped)
    return results

def process_document_sectional(filepath: str) -> dict[str, str]:
    if Path(filepath).suffix.lower() == ".pdf":
        import fitz
        doc = fitz.open(filepath)
        page = doc[0]
        mat = fitz.Matrix(3.0, 3.0)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
    else: img = Image.open(filepath)
    return _extract_sectional_tesseract(img)

def extract_amounts(text: str) -> list[str]:
    pattern = r"(?:€|EUR|USD|\$|£)?\s*\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?\s*(?:€|EUR|USD|\$|£)?"
    return [m.strip() for m in re.findall(pattern, text) if any(c.isdigit() for c in m)]
