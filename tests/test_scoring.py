"""Unit and property-based tests for scoring logic."""

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from app.scoring import compute_score, normalize, jaccard_score, sequence_matcher_score


# =============================================================================
# Property-Based Tests
# =============================================================================


class TestNormalizationInvariance:
    """Property 1: Score is invariant under case and whitespace changes."""

    @given(
        ref=st.text(min_size=1, max_size=50),
        model=st.text(min_size=1, max_size=50),
    )
    @settings(max_examples=100)
    def test_case_invariance(self, ref: str, model: str):
        """Score should be the same regardless of casing."""
        # Skip Unicode chars where upper/lower isn't round-trippable (e.g., ß→SS)
        assume(ref.lower() == ref.upper().lower())
        assume(model.lower() == model.upper().lower())
        score_original = compute_score(ref, model).score
        score_upper = compute_score(ref.upper(), model.upper()).score
        assert score_original == score_upper

    @given(
        ref=st.text(min_size=1, max_size=50),
        model=st.text(min_size=1, max_size=50),
    )
    @settings(max_examples=100)
    def test_whitespace_invariance(self, ref: str, model: str):
        """Score should be the same with added leading/trailing whitespace."""
        score_original = compute_score(ref, model).score
        score_padded = compute_score("  " + ref + "  ", "\t" + model + "\t").score
        assert score_original == score_padded


class TestExactMatch:
    """Property 2: Exact match yields perfect score."""

    @given(s=st.text(min_size=1, max_size=100).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_same_string_yields_1(self, s: str):
        """score(s, s) == 1.0 for any non-empty string."""
        assert compute_score(s, s).score == 1.0

    @given(
        s=st.text(
            alphabet=st.characters(
                whitelist_categories=("L", "N", "P", "S"),
                whitelist_characters=" ",
            ),
            min_size=1,
            max_size=100,
        ).filter(lambda x: x.strip())
    )
    @settings(max_examples=100)
    def test_case_variant_yields_1(self, s: str):
        """score(s, S.upper()) == 1.0 since normalization lowercases."""
        assume(s.lower() == s.upper().lower())
        assert compute_score(s, s.upper()).score == 1.0

    @given(s=st.text(min_size=1, max_size=100).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_whitespace_variant_yields_1(self, s: str):
        """score(s, '  s  ') == 1.0 since normalization strips."""
        assert compute_score(s, "  " + s + "  ").score == 1.0


class TestPartialScoreFormula:
    """Property 3: Partial score equals max(jaccard, sequence_matcher)."""

    @given(
        ref=st.text(min_size=1, max_size=50).filter(lambda x: x.strip()),
        model=st.text(min_size=1, max_size=50).filter(lambda x: x.strip()),
    )
    @settings(max_examples=100)
    def test_partial_score_is_max_of_metrics(self, ref: str, model: str):
        """For non-identical, non-empty normalized strings, score = max(jaccard, seq)."""
        norm_ref = normalize(ref)
        norm_model = normalize(model)
        assume(norm_ref != norm_model)
        assume(norm_ref != "")
        assume(norm_model != "")

        expected = max(
            jaccard_score(norm_ref, norm_model),
            sequence_matcher_score(norm_ref, norm_model),
        )
        actual = compute_score(ref, model).score
        assert actual == expected


class TestScoreBounds:
    """Property 4: Score is always between 0 and 1."""

    @given(
        ref=st.text(max_size=100),
        model=st.text(max_size=100),
    )
    @settings(max_examples=100)
    def test_score_bounded(self, ref: str, model: str):
        """0.0 <= score <= 1.0 for any pair of strings."""
        score = compute_score(ref, model).score
        assert 0.0 <= score <= 1.0


class TestOneEmptyYieldsZero:
    """Property 7: One empty + one non-empty yields score 0.0."""

    @given(s=st.text(min_size=1, max_size=100).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_empty_model_yields_zero(self, s: str):
        """score(s, '') == 0.0 for non-empty s."""
        assert compute_score(s, "").score == 0.0

    @given(s=st.text(min_size=1, max_size=100).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_empty_reference_yields_zero(self, s: str):
        """score('', s) == 0.0 for non-empty s."""
        assert compute_score("", s).score == 0.0

    @given(s=st.text(min_size=1, max_size=100).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_whitespace_only_model_yields_zero(self, s: str):
        """score(s, '   ') == 0.0 (whitespace-only treated as empty)."""
        assert compute_score(s, "   ").score == 0.0


class TestDeterminism:
    """Property 9: Identical inputs always produce identical outputs."""

    @given(
        ref=st.text(max_size=50),
        model=st.text(max_size=50),
    )
    @settings(max_examples=100)
    def test_repeated_calls_same_result(self, ref: str, model: str):
        """Calling compute_score twice yields identical results."""
        r1 = compute_score(ref, model)
        r2 = compute_score(ref, model)
        assert r1.score == r2.score
        assert r1.reason == r2.reason


# =============================================================================
# Unit Tests — Edge Cases
# =============================================================================


class TestEdgeCases:
    """Unit tests for edge cases."""

    def test_both_empty_yields_one(self):
        """Both empty strings → score 1.0."""
        result = compute_score("", "")
        assert result.score == 1.0
        assert "empty" in result.reason.lower()

    def test_both_whitespace_only_yields_one(self):
        """Both whitespace-only strings → score 1.0 (treated as empty)."""
        result = compute_score("   ", "\t\t")
        assert result.score == 1.0

    def test_one_empty_reference_yields_zero(self):
        """Empty reference + non-empty model → score 0.0."""
        result = compute_score("", "hello")
        assert result.score == 0.0
        assert "empty" in result.reason.lower() or "zero" in result.reason.lower()

    def test_one_empty_model_yields_zero(self):
        """Non-empty reference + empty model → score 0.0."""
        result = compute_score("hello", "")
        assert result.score == 0.0

    def test_whitespace_only_vs_nonempty_yields_zero(self):
        """Whitespace-only reference + non-empty model → score 0.0."""
        assert compute_score("   ", "hello").score == 0.0

    def test_exact_match_after_normalization(self):
        """Case-insensitive exact match → score 1.0."""
        result = compute_score("Paris", "paris")
        assert result.score == 1.0
        assert "exact match" in result.reason.lower()

    def test_partial_match_token_overlap(self):
        """Token overlap produces a meaningful partial score."""
        result = compute_score("the cat sat", "the cat")
        assert 0.0 < result.score < 1.0
        assert "partial" in result.reason.lower()

    def test_no_overlap_low_score(self):
        """Completely different strings yield a low score."""
        result = compute_score("apple", "banana")
        assert 0.0 <= result.score < 0.5

    def test_reason_always_populated(self):
        """Every result has a non-empty reason string."""
        cases = [("", ""), ("hello", ""), ("foo", "foo"), ("cat", "dog")]
        for ref, model in cases:
            result = compute_score(ref, model)
            assert isinstance(result.reason, str)
            assert len(result.reason) > 0
