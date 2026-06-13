"""Pydantic models for request and response validation."""

from pydantic import BaseModel


class EvaluationItem(BaseModel):
    """A single evaluation item with prompt, reference, and model answer."""

    id: str
    prompt: str
    reference_answer: str
    model_answer: str


class EvaluationRequest(BaseModel):
    """Request body containing a list of evaluation items."""

    items: list[EvaluationItem]


class ResultItem(BaseModel):
    """A single scored result with reasoning."""

    id: str
    score: float
    reason: str


class SummaryStats(BaseModel):
    """Aggregate statistics for the evaluation batch."""

    average_score: float
    number_items: int
    number_exact_matches: int
    number_failed_items: int


class EvaluationResponse(BaseModel):
    """Response containing per-item scores and overall summary."""

    results: list[ResultItem]
    summary: SummaryStats
