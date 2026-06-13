"""Integration tests for the /evaluate API endpoint."""

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st


# =============================================================================
# Endpoint Tests
# =============================================================================


class TestHealthCheck:
    """GET / health check endpoint."""

    def test_root_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_returns_service_info(self, client):
        data = client.get("/").json()
        assert data["service"] == "AI Answer Evaluator"
        assert "version" in data
        assert "docs" in data


class TestEvaluateEndpoint:
    """POST /evaluate endpoint."""

    def test_empty_items_list(self, client):
        """Empty items list returns summary with zeros."""
        response = client.post("/evaluate", json={"items": []})
        assert response.status_code == 200
        data = response.json()
        assert data["results"] == []
        assert data["summary"]["average_score"] == 0.0
        assert data["summary"]["number_items"] == 0
        assert data["summary"]["number_exact_matches"] == 0
        assert data["summary"]["number_failed_items"] == 0

    def test_sample_input(self, client):
        """Verify behavior with the assessment's sample dataset."""
        payload = {
            "items": [
                {
                    "id": "1",
                    "prompt": "What is 2 + 2?",
                    "reference_answer": "4",
                    "model_answer": "The answer is 4.",
                },
                {
                    "id": "2",
                    "prompt": "Name one primary color.",
                    "reference_answer": "red",
                    "model_answer": "blue",
                },
                {
                    "id": "3",
                    "prompt": "What planet do humans live on?",
                    "reference_answer": "Earth",
                    "model_answer": "Humans live on Earth.",
                },
                {
                    "id": "4",
                    "prompt": "Reply with exactly: approved",
                    "reference_answer": "approved",
                    "model_answer": "Approved",
                },
            ]
        }
        response = client.post("/evaluate", json=payload)
        assert response.status_code == 200
        data = response.json()

        # Verify per-item structure
        assert len(data["results"]) == 4
        for r in data["results"]:
            assert "id" in r
            assert "score" in r
            assert "reason" in r
            assert 0.0 <= r["score"] <= 1.0
            assert len(r["reason"]) > 0

        # Item 4: exact match after normalization
        item4 = next(r for r in data["results"] if r["id"] == "4")
        assert item4["score"] == 1.0
        assert "exact match" in item4["reason"].lower()

        # Verify summary structure
        summary = data["summary"]
        assert summary["number_items"] == 4
        assert summary["number_exact_matches"] == 1  # Only "approved"
        assert summary["number_failed_items"] == 0   # None scored exactly 0.0

        # Average score is the mean
        scores = [r["score"] for r in data["results"]]
        assert abs(summary["average_score"] - sum(scores) / len(scores)) < 1e-9

    @given(n=st.integers(min_value=1, max_value=10))
    @settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_result_count_matches_input(self, client, n: int):
        """Response results list has exactly N items."""
        items = [
            {
                "id": f"item-{i}",
                "prompt": f"Question {i}",
                "reference_answer": f"answer {i}",
                "model_answer": f"response {i}",
            }
            for i in range(n)
        ]
        response = client.post("/evaluate", json={"items": items})
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == n
        assert data["summary"]["number_items"] == n

    @given(n=st.integers(min_value=1, max_value=10))
    @settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_overall_is_arithmetic_mean(self, client, n: int):
        """average_score == sum(scores) / N."""
        items = [
            {
                "id": f"item-{i}",
                "prompt": f"Q{i}",
                "reference_answer": f"ref {i}",
                "model_answer": f"model {i}",
            }
            for i in range(n)
        ]
        response = client.post("/evaluate", json={"items": items})
        data = response.json()
        scores = [r["score"] for r in data["results"]]
        expected_mean = sum(scores) / len(scores)
        assert abs(data["summary"]["average_score"] - expected_mean) < 1e-9

    def test_endpoint_determinism(self, client):
        """Calling /evaluate twice with same payload yields same response."""
        payload = {
            "items": [
                {
                    "id": "1",
                    "prompt": "What is 2+2?",
                    "reference_answer": "4",
                    "model_answer": "The answer is 4.",
                }
            ]
        }
        r1 = client.post("/evaluate", json=payload)
        r2 = client.post("/evaluate", json=payload)
        assert r1.json() == r2.json()

    def test_summary_exact_match_count(self, client):
        """Summary correctly counts exact matches."""
        payload = {
            "items": [
                {"id": "1", "prompt": "Q", "reference_answer": "yes", "model_answer": "YES"},
                {"id": "2", "prompt": "Q", "reference_answer": "no", "model_answer": "no"},
                {"id": "3", "prompt": "Q", "reference_answer": "foo", "model_answer": "bar"},
            ]
        }
        response = client.post("/evaluate", json=payload)
        data = response.json()
        assert data["summary"]["number_exact_matches"] == 2  # "yes"/"YES" and "no"/"no"

    def test_summary_failed_items_count(self, client):
        """Summary correctly counts failed items (score == 0.0)."""
        payload = {
            "items": [
                {"id": "1", "prompt": "Q", "reference_answer": "hello", "model_answer": ""},
                {"id": "2", "prompt": "Q", "reference_answer": "", "model_answer": "world"},
                {"id": "3", "prompt": "Q", "reference_answer": "a", "model_answer": "a"},
            ]
        }
        response = client.post("/evaluate", json=payload)
        data = response.json()
        assert data["summary"]["number_failed_items"] == 2  # Both empty-vs-nonempty


class TestValidationErrors:
    """HTTP 422 responses for invalid input."""

    def test_missing_id_field(self, client):
        payload = {"items": [{"prompt": "Q", "reference_answer": "A", "model_answer": "B"}]}
        assert client.post("/evaluate", json=payload).status_code == 422

    def test_missing_reference_answer(self, client):
        payload = {"items": [{"id": "1", "prompt": "Q", "model_answer": "B"}]}
        assert client.post("/evaluate", json=payload).status_code == 422

    def test_missing_model_answer(self, client):
        payload = {"items": [{"id": "1", "prompt": "Q", "reference_answer": "A"}]}
        assert client.post("/evaluate", json=payload).status_code == 422

    def test_null_id_field(self, client):
        payload = {"items": [{"id": None, "prompt": "Q", "reference_answer": "A", "model_answer": "B"}]}
        assert client.post("/evaluate", json=payload).status_code == 422

    def test_null_reference_answer(self, client):
        payload = {"items": [{"id": "1", "prompt": "Q", "reference_answer": None, "model_answer": "B"}]}
        assert client.post("/evaluate", json=payload).status_code == 422

    def test_invalid_body_not_object(self, client):
        response = client.post(
            "/evaluate",
            content='[{"id":"1"}]',
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422

    def test_invalid_body_string(self, client):
        response = client.post(
            "/evaluate",
            content='"hello"',
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422

    def test_missing_prompt_field(self, client):
        payload = {"items": [{"id": "1", "reference_answer": "A", "model_answer": "B"}]}
        assert client.post("/evaluate", json=payload).status_code == 422
