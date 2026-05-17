from PIL import Image, ImageDraw
import pytesseract
import os

# Create a simple image with clear text
img = Image.new('RGB', (400, 100), color=(255, 255, 255))
d = ImageDraw.Draw(img)
d.text((20, 40), "TOTAL AMOUNT: $150.00", fill=(0, 0, 0))
img.save('test_ocr_debug.png')

# Try standard extraction
text_std = pytesseract.image_to_string(Image.open('test_ocr_debug.png'))
print(f"Standard OCR: '{text_std.strip()}'")

# Try with different PSM
text_psm3 = pytesseract.image_to_string(Image.open('test_ocr_debug.png'), config='--psm 3')
print(f"PSM 3 OCR: '{text_psm3.strip()}'")

text_psm6 = pytesseract.image_to_string(Image.open('test_ocr_debug.png'), config='--psm 6')
print(f"PSM 6 OCR: '{text_psm6.strip()}'")
