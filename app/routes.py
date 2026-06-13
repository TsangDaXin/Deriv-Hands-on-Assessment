"""API route handlers."""

from fastapi import APIRouter

from app.models import EvaluationRequest, EvaluationResponse, ResultItem, SummaryStats
from app.scoring import compute_score

router = APIRouter()


@router.get("/")
def root():
    """Health check and API info."""
    return {
        "service": "AI Answer Evaluator",
        "version": "1.0.0",
        "usage": "POST /evaluate with a JSON body containing an 'items' list",
        "docs": "/docs",
    }


@router.post("/evaluate", response_model=EvaluationResponse)
def evaluate(request: EvaluationRequest):
    """Score model answers against reference answers.

    Accepts a list of evaluation items and returns per-item scores
    with reasoning, plus an overall summary with aggregate statistics.
    """
    results = []
    for item in request.items:
        result = compute_score(item.reference_answer, item.model_answer)
        results.append(ResultItem(id=item.id, score=result.score, reason=result.reason))

    scores = [r.score for r in results]
    average_score = sum(scores) / len(scores) if scores else 0.0
    number_exact_matches = sum(1 for s in scores if s == 1.0)
    number_failed_items = sum(1 for s in scores if s == 0.0)

    summary = SummaryStats(
        average_score=average_score,
        number_items=len(results),
        number_exact_matches=number_exact_matches,
        number_failed_items=number_failed_items,
    )

    return EvaluationResponse(results=results, summary=summary)
