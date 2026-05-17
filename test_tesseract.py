import pytesseract
from PIL import Image
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))
from src.document_processor import _extract_with_tesseract

def test_tesseract_standalone(image_path):
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return

    print(f"--- Testing Tesseract on: {image_path} ---")
    try:
        # Load image
        img = Image.open(image_path)
        
        # Run our new extraction function
        text = _extract_with_tesseract(img)
        
        print("\n--- EXTRACTED TEXT ---")
        if text.strip():
            print(text)
            print("\n✅ Success! Tesseract successfully read the image.")
        else:
            print("[No text found]")
            print("\n⚠️ Tesseract ran but didn't find any text. Check if the image is clear.")
            
    except Exception as e:
        print(f"❌ Critical Error: {e}")

if __name__ == "__main__":
    # If the user has a sample image, they can pass it as an argument
    # Otherwise, we warn them.
    if len(sys.argv) > 1:
        test_tesseract_standalone(sys.argv[1])
    else:
        print("💡 Usage: python test_tesseract.py path/to/your/image.jpg")
        print("Since you just generated PDFs, you can try converting one to an image or upload a real receipt.")
