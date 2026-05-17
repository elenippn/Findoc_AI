import os
import sys
import glob
import json
import pytesseract
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image

# --- CONFIGURATION ---
LIMIT_CRYSTAL = 50  # Set to None for no limit
LIMIT_NOISY = 1    # Set to None for no limit
# ---------------------

if os.name == "nt":
    tesseract_exe = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if tesseract_exe.exists():
        pytesseract.pytesseract.tesseract_cmd = str(tesseract_exe)

# Add project root to sys.path to allow imports from src
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

# We import the processing logic to stay consistent with the "Ultra-Heavy" procedure
# Even though these are private, we use them to ensure the "procedure" is identical
from src.document_processor import _heavy_preprocessing

def extract_detailed_data(image, page_num=1, scale=2.0):
    """
    Runs Tesseract image_to_data on the sharpened variant of the image
    to extract text with bboxes, confidence, and page info.
    """
    # Use the same 'Ultra-Heavy' sharpening strategy from document_processor
    # We use a consistent scale for data extraction
    variants = _heavy_preprocessing(image, scale=scale) 
    sharpened = variants[2] # Strategy 3: Sharpened Grayscale is best for structure
    
    # Identify languages (same logic as in document_processor)
    try:
        langs = pytesseract.get_languages()
        lang_str = "eng+ell" if "ell" in langs else "eng"
    except Exception:
        lang_str = "eng"
        
    # Get detailed data
    data = pytesseract.image_to_data(sharpened, lang=lang_str, config='--oem 3 --psm 6', output_type=pytesseract.Output.DICT)
    
    n_boxes = len(data['text'])
    results = []
    
    # Grouping by line (block_num, par_num, line_num)
    lines = {}
    for i in range(n_boxes):
        conf = int(data['conf'][i])
        if conf == -1: continue # Skip non-text blocks
        
        text = str(data['text'][i]).strip()
        if not text: continue
        
        key = (data['block_num'][i], data['par_num'][i], data['line_num'][i])
        if key not in lines:
            lines[key] = {
                "text": [],
                "left": data['left'][i],
                "top": data['top'][i],
                "right": data['left'][i] + data['width'][i],
                "bottom": data['top'][i] + data['height'][i],
                "conf": []
            }
        
        lines[key]["text"].append(text)
        lines[key]["left"] = min(lines[key]["left"], data['left'][i])
        lines[key]["top"] = min(lines[key]["top"], data['top'][i])
        lines[key]["right"] = max(lines[key]["right"], data['left'][i] + data['width'][i])
        lines[key]["bottom"] = max(lines[key]["bottom"], data['top'][i] + data['height'][i])
        lines[key]["conf"].append(float(conf) / 100.0)

    for key in sorted(lines.keys()):
        line_data = lines[key]
        full_text = " ".join(line_data["text"]).strip()
        if not full_text: continue
        
        avg_conf = sum(line_data["conf"]) / len(line_data["conf"])
        
        # Rescale bboxes back to original image size
        rescaled_bbox = [
            int(line_data["left"] / scale),
            int(line_data["top"] / scale),
            int(line_data["right"] / scale),
            int(line_data["bottom"] / scale)
        ]
        
        results.append({
            "text": full_text,
            "page": page_num,
            "bbox": rescaled_bbox,
            "confidence": round(avg_conf, 2)
        })
    return results

def process_file_detailed(filepath):
    ext = Path(filepath).suffix.lower()
    filename = Path(filepath).name
    
    if ext in {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}:
        img = Image.open(filepath)
        return extract_detailed_data(img, page_num=1)
    
    elif ext == ".pdf":
        results = []
        try:
            import fitz
            doc = fitz.open(filepath)
            for page_idx, page in enumerate(doc):
                # Render page at 2x for OCR consistency
                mat = fitz.Matrix(2.0, 2.0)
                pix = page.get_pixmap(matrix=mat)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                
                # Note: scale inside extract_detailed_data is on top of this 2x render
                # So we pass scale=1.0 if we consider this render as the base
                # Or just use the original PDF page size and OCR it
                page_results = extract_detailed_data(img, page_num=page_idx + 1, scale=2.0)
                results.extend(page_results)
            doc.close()
        except Exception as e:
            print(f"Error processing PDF {filename}: {e}")
        return results
    
    return []

def main():
    load_dotenv()
    
    # Configuration mapping
    dirs_with_limits = [
        {"path": os.path.join(project_root, "crystal_photos"), "limit": LIMIT_CRYSTAL},
        {"path": os.path.join(project_root, "noisy_photos"), "limit": LIMIT_NOISY}
    ]
    
    # Search for common image and document extensions
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.tiff", "*.tif", "*.bmp", "*.webp", "*.pdf"]
    
    file_paths = []
    for item in dirs_with_limits:
        d = item["path"]
        limit = item["limit"]
        
        if not os.path.exists(d):
            continue
            
        dir_files = []
        for ext in extensions:
            dir_files.extend(glob.glob(os.path.join(d, "**", ext), recursive=True))
        
        # Sort files to ensure deterministic behavior when limiting
        dir_files.sort()

        # Apply limit if specified
        if limit is not None:
            dir_files = dir_files[:limit]
            
        file_paths.extend(dir_files)
    
    if not file_paths:
        print(f"No files found.")
        return

    print(f"Found {len(file_paths)} files total (Limits: Crystal={LIMIT_CRYSTAL}, Noisy={LIMIT_NOISY}). Starting OCR scan...")
    
    all_extracted_data = []

    for i, file_path in enumerate(file_paths, 1):
        filename = os.path.basename(file_path)
        print(f"[{i}/{len(file_paths)}] Processing: {filename}...")
        
        try:
            detailed_data = process_file_detailed(file_path)
            
            all_extracted_data.append({
                "image": filename,
                "data": detailed_data
            })
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    # Output result to a JSON file
    output_file = os.path.join(project_root, "ocr_tool", "extracted_text.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_extracted_data, f, ensure_ascii=False, indent=4)
    
    print("-" * 30)
    print(f"Detailed OCR Scan Complete!")
    print(f"Results saved to: {output_file}")
    print("-" * 30)

if __name__ == "__main__":
    main()
