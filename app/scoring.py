"""Deterministic scoring functions for answer evaluation.

All scoring is local — no external API calls. Given the same input,
these functions always produce the same output.

Architecture note:
    The scoring logic is deliberately isolated from the API layer.
    To add a new scoring strategy (e.g., embedding-based cosine similarity,
    Levenshtein distance, BM25), add a new function here and update
    `compute_score` to incorporate it. No changes to routes or models needed.
"""

import difflib
from dataclasses import dataclass


@dataclass
class ScoreResult:
    """Result of scoring a single item, including the reason."""

    score: float
    reason: str


def normalize(text: str) -> str:
    """Lowercase and strip leading/trailing whitespace."""
    return text.lower().strip()


def jaccard_score(a: str, b: str) -> float:
    """Compute Jaccard similarity over whitespace-delimited token sets.

    Jaccard index = |intersection| / |union|

    Args:
        a: First normalized string.
        b: Second normalized string.

    Returns:
        Float between 0.0 and 1.0 representing token overlap.
    """
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


def sequence_matcher_score(a: str, b: str) -> float:
    """Compute SequenceMatcher ratio between two strings.

    Uses Python's difflib.SequenceMatcher which finds the longest
    contiguous matching subsequence.

    Args:
        a: First normalized string.
        b: Second normalized string.

    Returns:
        Float between 0.0 and 1.0 representing sequence similarity.
    """
    return difflib.SequenceMatcher(None, a, b).ratio()


def compute_score(reference: str, model_answer: str) -> ScoreResult:
    """Compute the final similarity score for a single evaluation item.

    Scoring rules (applied in order):
        1. Normalize both strings (lowercase + strip).
        2. Both empty after normalization → 1.0
        3. Exactly one empty → 0.0
        4. Exact match after normalization → 1.0
        5. Otherwise → max(jaccard_score, sequence_matcher_score)

    Args:
        reference: The expected correct answer.
        model_answer: The AI-generated answer to evaluate.

    Returns:
        ScoreResult with score (0.0–1.0) and human-readable reason.
    """
    norm_ref = normalize(reference)
    norm_model = normalize(model_answer)

    # Both empty after normalization
    if norm_ref == "" and norm_model == "":
        return ScoreResult(
            score=1.0,
            reason="Both reference and model answers are empty — treated as match",
        )

    # Exactly one empty
    if norm_ref == "" or norm_model == "":
        return ScoreResult(
            score=0.0,
            reason="Zero score: one answer is empty or whitespace-only",
        )

    # Exact match
    if norm_ref == norm_model:
        return ScoreResult(
            score=1.0,
            reason="Exact match after normalization (case-insensitive, whitespace-trimmed)",
        )

    # Partial match: max of both metrics
    jaccard = jaccard_score(norm_ref, norm_model)
    seq_ratio = sequence_matcher_score(norm_ref, norm_model)
    best_score = max(jaccard, seq_ratio)

    method = "Jaccard token overlap" if jaccard >= seq_ratio else "SequenceMatcher ratio"
    return ScoreResult(
        score=best_score,
        reason=f"Partial match via {method} (jaccard={jaccard:.4f}, seq_match={seq_ratio:.4f})",
    )
