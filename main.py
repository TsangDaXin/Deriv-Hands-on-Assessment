"""AI Answer Evaluator — Entry point.

A lightweight FastAPI service that evaluates AI model answers against
reference answers using deterministic, local-only scoring algorithms.

Run with:
    uvicorn main:app --reload
"""

from fastapi import FastAPI

from app.routes import router

app = FastAPI(
    title="AI Answer Evaluator",
    description="Evaluates AI model answers against reference answers using deterministic scoring.",
    version="1.0.0",
)

app.include_router(router)
