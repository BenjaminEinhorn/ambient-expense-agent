import os
from decimal import Decimal

from google import genai

THRESHOLD = Decimal("100.00")
MODEL_NAME = "gemini-3.1-flash-lite"


def create_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Set GEMINI_API_KEY in the project's .env, then restart the playground."
        )
    return genai.Client(vertexai=False, api_key=api_key)
