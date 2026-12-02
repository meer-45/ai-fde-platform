import time
from google import genai
from google.genai import types

from ai_fde_platform.config import settings
from ai_fde_platform.schemas import AnalysisResult, TokenUsage

client = genai.Client(api_key=settings.gemini_api_key)

SYSTEM_PROMPT = (
    "You are a precise text analysis engine. Extract an accurate summary, "
    "concrete key points, and overall sentiment strictly grounded in the input text."
)


async def analyze_text(text: str) -> tuple[AnalysisResult, TokenUsage, int]:
    start = time.perf_counter()

    response = await client.aio.models.generate_content(
        model=settings.gemini_model,
        contents=text,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=AnalysisResult,
        ),
    )

    latency_ms = int((time.perf_counter() - start) * 1000)

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    result = AnalysisResult.model_validate_json(response.text)

    meta = response.usage_metadata
    usage = TokenUsage(
        prompt_tokens=meta.prompt_token_count or 0 if meta else 0,
        output_tokens=meta.candidates_token_count or 0 if meta else 0,
        total_tokens=meta.total_token_count or 0 if meta else 0,
    )

    return result, usage, latency_ms