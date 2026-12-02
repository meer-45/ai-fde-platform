from typing import Annotated
from fastapi import FastAPI, HTTPException, Path, status
from google.genai import errors as genai_errors

from ai_fde_platform.config import settings
from ai_fde_platform.schemas import AnalyzeRequest, AnalyzeResponse
from ai_fde_platform.services.llm import analyze_text

app = FastAPI(title="AI FDE Platform", version="0.1.0")

ANALYSES_DB: dict[int, AnalyzeResponse] = {}


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.gemini_model}


@app.post(
    "/analyses",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_analysis(payload: AnalyzeRequest):
    try:
        result, usage, latency_ms = await analyze_text(payload.text)
    except genai_errors.APIError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gemini API error: {exc.message}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process analysis.",
        ) from exc

    new_id = len(ANALYSES_DB) + 1
    record = AnalyzeResponse(
        id=new_id,
        model=settings.gemini_model,
        latency_ms=latency_ms,
        usage=usage,
        **result.model_dump(),
    )
    ANALYSES_DB[new_id] = record
    return record


@app.get("/analyses/{analysis_id}", response_model=AnalyzeResponse)
async def get_analysis(analysis_id: Annotated[int, Path(ge=1)]):
    if analysis_id not in ANALYSES_DB:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis not found",
        )
    return ANALYSES_DB[analysis_id]