"""
LLM client — Google Gemini (δωρεάν tier μέσω Google AI Studio).
"""

import base64

from google import genai
from google.genai import types

# Google AI Studio id: gemini-3-flash-preview (= google/gemini-3-flash-preview στο OpenRouter)
VISION_MODEL = "gemini-3-flash-preview"
CHAT_MODEL = "gemini-3-flash-preview"

_OCR_PROMPT = (
    "You are a financial document OCR specialist. "
    "Extract ALL text from this invoice/receipt image exactly as it appears. "
    "Preserve: vendor names, dates, line items with quantities and prices, "
    "subtotals, taxes, and total amounts. "
    "Format clearly with line breaks. Do NOT add information not present in the image. "
    "Document filename: {filename}"
)


class GeminiClient:
    """Thin wrapper around the Gemini API for vision OCR and chat."""

    def __init__(self, api_key: str):
        self._api_key = api_key
        self._client = genai.Client(api_key=api_key)

    def extract_from_image(self, image_b64: str, filename: str) -> str:
        image_bytes = base64.standard_b64decode(image_b64)
        response = self._client.models.generate_content(
            model=VISION_MODEL,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                _OCR_PROMPT.format(filename=filename),
            ],
        )
        return response.text

    def chat(self, system: str, messages: list[dict], max_tokens: int = 1024) -> str:
        contents = []
        for msg in messages:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])],
                )
            )

        response = self._client.models.generate_content(
            model=CHAT_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
            ),
        )
        return response.text
