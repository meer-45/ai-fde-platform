from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(
        min_length=10,
        max_length=5000,
        description="The text that needs to be analyzed.",
    )


class AnalysisResult(BaseModel):
    """Exact JSON shape enforced on Gemini."""

    summary: str = Field(description="A concise 1-2 sentence summary of the text.")
    key_points: list[str] = Field(description="3 to 5 bullet-point takeaways.")
    sentiment: Literal["positive", "negative", "neutral"]


class TokenUsage(BaseModel):
    prompt_tokens: int
    output_tokens: int
    total_tokens: int


class AnalyzeResponse(AnalysisResult):
    """Full API response returned to the client (LLM output + server metadata)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    model: str
    latency_ms: int
    usage: TokenUsage