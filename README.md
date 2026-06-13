# AI Answer Evaluator

A lightweight FastAPI service that evaluates AI model answers against reference answers using deterministic, local-only scoring algorithms. Built for QA teams testing prompt/response quality before releasing AI features.

**No external LLM API calls. Fully local. Fully deterministic.**

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Request-Response Flow](#request-response-flow)
- [Scoring Algorithm Flow](#scoring-algorithm-flow)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the Service](#running-the-service)
- [API Usage](#api-usage)
- [Running Tests](#running-tests)
- [Project Structure](#project-structure)
- [Scoring Rules](#scoring-rules)
- [Edge Cases Handled](#edge-cases-handled)
- [Design Decisions & Tradeoffs](#design-decisions--tradeoffs)
- [Future Improvements](#future-improvements)
- [For Future Developers](#for-future-developers)

---

## System Architecture

```mermaid
graph TB
    subgraph Client Layer
        A[HTTP Client<br/>curl / Postman / Frontend]
    end

    subgraph FastAPI Application
        B[main.py<br/>App Entry Point]
        C[app/routes.py<br/>Route Handlers]
        D[app/models.py<br/>Pydantic Models<br/>Request/Response Validation]
        E[app/scoring.py<br/>Scoring Engine<br/>Pure Functions]
    end

    subgraph Scoring Algorithms
        F[normalize<br/>lowercase + strip]
        G[jaccard_score<br/>Token Set Overlap]
        H[sequence_matcher_score<br/>difflib.SequenceMatcher]
    end

    A -->|POST /evaluate| B
    B --> C
    C --> D
    D -->|Validated Input| C
    C --> E
    E --> F
    E --> G
    E --> H
    G --> E
    H --> E
    E -->|ScoreResult| C
    C -->|JSON Response| A

    style A fill:#e1f5fe
    style B fill:#fff3e0
    style C fill:#fff3e0
    style D fill:#f3e5f5
    style E fill:#e8f5e9
    style F fill:#e8f5e9
    style G fill:#e8f5e9
    style H fill:#e8f5e9
```

---

## Request-Response Flow

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI
    participant Pydantic
    participant Router
    participant Scoring

    Client->>FastAPI: POST /evaluate (JSON body)
    FastAPI->>Pydantic: Validate request schema
    
    alt Invalid Input
        Pydantic-->>Client: 422 Unprocessable Entity
    end

    Pydantic->>Router: EvaluationRequest (validated)
    
    loop For each EvaluationItem
        Router->>Scoring: compute_score(reference, model_answer)
        Scoring->>Scoring: normalize(reference)
        Scoring->>Scoring: normalize(model_answer)
        
        alt Both empty
            Scoring-->>Router: ScoreResult(1.0, "both empty")
        else One empty
            Scoring-->>Router: ScoreResult(0.0, "one empty")
        else Exact match
            Scoring-->>Router: ScoreResult(1.0, "exact match")
        else Partial match
            Scoring->>Scoring: jaccard_score()
            Scoring->>Scoring: sequence_matcher_score()
            Scoring->>Scoring: max(jaccard, seq_matcher)
            Scoring-->>Router: ScoreResult(partial, "reason")
        end
    end

    Router->>Router: Calculate summary stats
    Router-->>Client: 200 OK (results + summary)
```

---

## Scoring Algorithm Flow

```mermaid
flowchart TD
    A[Input: reference_answer, model_answer] --> B[Normalize Both<br/>lowercase + strip whitespace]
    B --> C{Both empty<br/>after normalization?}
    C -->|Yes| D[Score = 1.0<br/>Reason: Both empty]
    C -->|No| E{One is empty?}
    E -->|Yes| F[Score = 0.0<br/>Reason: One empty]
    E -->|No| G{Exact match?}
    G -->|Yes| H[Score = 1.0<br/>Reason: Exact match]
    G -->|No| I[Compute Jaccard<br/>Token Set Overlap]
    I --> J[Compute SequenceMatcher<br/>Character Ratio]
    J --> K[Score = max Jaccard, SeqMatcher]
    K --> L[Reason: Partial match via<br/>winning algorithm name]

    style D fill:#c8e6c9
    style F fill:#ffcdd2
    style H fill:#c8e6c9
    style L fill:#fff9c4
```

---

## Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.10+ | Runtime |
| pip | latest | Package manager |
| Git | any | Version control |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/TsangDaXin/Deriv-Hands-on-Assessment.git
cd Deriv-Hands-on-Assessment
```

### 2. Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
# Production only
pip install -r requirements.txt

# With test dependencies
pip install -r requirements-dev.txt
```

### Dependencies breakdown

**Production (`requirements.txt`):**
| Package | Purpose |
|---------|---------|
| `fastapi` | Web framework |
| `uvicorn` | ASGI server |
| `pydantic` | Data validation |

**Development (`requirements-dev.txt`):**
| Package | Purpose |
|---------|---------|
| `pytest` | Test runner |
| `httpx` | HTTP test client |
| `hypothesis` | Property-based testing |

---

## Running the Service

```bash
uvicorn main:app --reload
```

The server starts at `http://127.0.0.1:8000`

| URL | Description |
|-----|-------------|
| `http://127.0.0.1:8000/` | Health check / service info |
| `http://127.0.0.1:8000/docs` | Interactive Swagger UI |
| `http://127.0.0.1:8000/redoc` | ReDoc documentation |

---

## API Usage

### `GET /` — Health Check

```bash
curl http://127.0.0.1:8000/
```

Response:
```json
{
  "service": "AI Answer Evaluator",
  "version": "1.0.0",
  "usage": "POST /evaluate with a JSON body containing an 'items' list",
  "docs": "/docs"
}
```

### `POST /evaluate` — Evaluate Answers

**Request:**

```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```

Or with inline JSON:

```bash
curl -X POST http://127.0.0.1:8000/evaluate ^
  -H "Content-Type: application/json" ^
  -d "{\"items\":[{\"id\":\"1\",\"prompt\":\"What is 2 + 2?\",\"reference_answer\":\"4\",\"model_answer\":\"The answer is 4.\"},{\"id\":\"2\",\"prompt\":\"Name one primary color.\",\"reference_answer\":\"red\",\"model_answer\":\"blue\"},{\"id\":\"3\",\"prompt\":\"What planet do humans live on?\",\"reference_answer\":\"Earth\",\"model_answer\":\"Humans live on Earth.\"},{\"id\":\"4\",\"prompt\":\"Reply with exactly: approved\",\"reference_answer\":\"approved\",\"model_answer\":\"Approved\"}]}"
```

**Response:**

```json
{
  "results": [
    {
      "id": "1",
      "score": 0.1176,
      "reason": "Partial match via SequenceMatcher ratio (jaccard=0.0000, seq_match=0.1176)"
    },
    {
      "id": "2",
      "score": 0.2857,
      "reason": "Partial match via SequenceMatcher ratio (jaccard=0.0000, seq_match=0.2857)"
    },
    {
      "id": "3",
      "score": 0.3846,
      "reason": "Partial match via SequenceMatcher ratio (jaccard=0.0000, seq_match=0.3846)"
    },
    {
      "id": "4",
      "score": 1.0,
      "reason": "Exact match after normalization (case-insensitive, whitespace-trimmed)"
    }
  ],
  "summary": {
    "average_score": 0.447,
    "number_items": 4,
    "number_exact_matches": 1,
    "number_failed_items": 0
  }
}
```

### Input Schema

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `items` | array | Yes | List of evaluation items |
| `items[].id` | string | Yes | Unique identifier |
| `items[].prompt` | string | Yes | The original question |
| `items[].reference_answer` | string | Yes | Expected correct answer |
| `items[].model_answer` | string | Yes | AI-generated answer |

### Output Schema

**Per-item results:**

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Matches input item ID |
| `score` | float | Score in [0.0, 1.0] |
| `reason` | string | Human-readable scoring rationale |

**Summary statistics:**

| Field | Type | Description |
|-------|------|-------------|
| `average_score` | float | Arithmetic mean of all scores |
| `number_items` | int | Total items evaluated |
| `number_exact_matches` | int | Items scoring exactly 1.0 |
| `number_failed_items` | int | Items scoring exactly 0.0 |

---

## Running Tests

### Run all tests

```bash
pytest -v
```

### Run specific test files

```bash
# Scoring logic tests (unit + property-based)
pytest tests/test_scoring.py -v

# API integration tests
pytest tests/test_api.py -v
```

### Run with coverage (optional)

```bash
pip install pytest-cov
pytest --cov=app --cov-report=term-missing
```

### Test categories

| File | Type | What it tests |
|------|------|---------------|
| `tests/test_scoring.py` | Unit + Property | Normalization, exact match, partial scoring, bounds, edge cases |
| `tests/test_api.py` | Integration | Endpoint responses, validation errors, summary stats |

### Property-based tests (Hypothesis)

These use randomized inputs (100 examples each) to verify invariants:
- Score is always between 0.0 and 1.0
- Normalization is case/whitespace invariant
- Exact match always yields 1.0
- Empty inputs yield 0.0
- Results are deterministic

---

## Project Structure

```
├── main.py                  # App entry point (uvicorn main:app)
├── app/
│   ├── __init__.py          # Package marker
│   ├── models.py            # Pydantic request/response schemas
│   ├── routes.py            # API route handlers
│   └── scoring.py           # Scoring engine (pure functions, no dependencies)
├── tests/
│   ├── __init__.py          # Package marker
│   ├── conftest.py          # Shared pytest fixtures (TestClient)
│   ├── test_scoring.py      # Unit + property tests for scoring logic
│   └── test_api.py          # Integration tests for endpoints
├── sample_request.json      # Ready-made dataset for manual testing
├── requirements.txt         # Production dependencies
├── requirements-dev.txt     # Development/test dependencies
├── pyproject.toml           # Project metadata + pytest config
├── .gitignore               # Git exclusions
└── README.md                # This file
```

---

## Scoring Rules

Applied in strict order:

| Step | Condition | Score | Reason |
|------|-----------|-------|--------|
| 1 | Normalize both strings (lowercase + strip) | — | Preprocessing |
| 2 | Both empty after normalization | 1.0 | Vacuous truth |
| 3 | Exactly one is empty | 0.0 | Missing answer |
| 4 | Strings are identical | 1.0 | Perfect match |
| 5 | Otherwise | max(Jaccard, SeqMatcher) | Best partial score |

### Jaccard Token Overlap

```
tokens_a = {"the", "cat", "sat"}
tokens_b = {"the", "cat"}
jaccard = |intersection| / |union| = 2/3 = 0.667
```

### SequenceMatcher Ratio

Uses `difflib.SequenceMatcher` to find the longest contiguous matching subsequences and returns a ratio between 0.0 and 1.0.

---

## Edge Cases Handled

| Case | Input | Result |
|------|-------|--------|
| Case normalization | ref="Paris", model="PARIS" | 1.0 (exact match) |
| Whitespace tolerance | ref="  hello  ", model="hello" | 1.0 (exact match) |
| Both empty | ref="", model="" | 1.0 |
| Whitespace-only | ref="   ", model="\t" | 1.0 (both normalize to empty) |
| One empty | ref="hello", model="" | 0.0 |
| Missing fields | Any field missing | HTTP 422 |
| Null values | Any field null | HTTP 422 |
| Invalid JSON body | Not an object | HTTP 422 |
| Empty items list | items=[] | 200, average_score=0.0 |

---

## Design Decisions & Tradeoffs

| Decision | Why | Tradeoff |
|----------|-----|----------|
| **FastAPI** | Auto-generates OpenAPI docs, Pydantic validation built-in, async-ready | Heavier than raw Flask for this size |
| **Dual scoring (Jaccard + SeqMatcher)** | Jaccard catches word overlap; SeqMatcher catches character similarity | Takes `max()` which is generous — may overrate poor answers |
| **No external LLM** | Deterministic, offline, no API keys, no cost, no rate limits | Cannot understand semantics ("blue" ≠ "red" but still scores > 0) |
| **Pydantic validation** | Zero manual input checking code, structured error responses | Less control over error message formatting |
| **Separated scoring module** | Pure functions, easy to test and extend independently | Slightly more files for a small project |
| **Property-based testing** | Finds edge cases humans miss, proves invariants hold universally | Slower test execution, more complex test code |

---

## Future Improvements

```mermaid
graph LR
    subgraph Phase 1 - Current
        A[Token Overlap<br/>Jaccard]
        B[Character Similarity<br/>SequenceMatcher]
    end

    subgraph Phase 2 - Near Term
        C[Semantic Similarity<br/>sentence-transformers]
        D[Configurable Thresholds<br/>pass/fail cutoffs]
        E[Batch File Upload<br/>CSV/JSONL support]
    end

    subgraph Phase 3 - Long Term
        F[Result Persistence<br/>SQLite/PostgreSQL]
        G[Dashboard UI<br/>Score Visualization]
        H[Async Processing<br/>Celery/Background Tasks]
        I[Multi-Model Comparison<br/>A/B Testing]
    end

    A --> C
    B --> C
    A --> D
    B --> E
    C --> F
    D --> G
    E --> H
    F --> I
```

### Near-Term Extensions

| Feature | Effort | Impact | How |
|---------|--------|--------|-----|
| **Semantic scoring** | Medium | High | Add `sentence-transformers`, compute cosine similarity of embeddings in `scoring.py` |
| **Configurable pass/fail** | Low | Medium | Add optional `threshold` field to request; return `pass`/`fail` per item |
| **CSV/JSONL upload** | Low | Medium | Add `POST /evaluate/file` endpoint with `UploadFile` |
| **Weighted scoring** | Low | Medium | Allow per-item weights in request; compute weighted average |

### Long-Term Roadmap

| Feature | Description |
|---------|-------------|
| **Result persistence** | Store evaluations in SQLite for trend analysis |
| **Async workers** | Celery or FastAPI BackgroundTasks for large batches (1000+ items) |
| **Dashboard** | Simple HTML/JS frontend showing score distributions |
| **Multi-model A/B** | Compare outputs from multiple models against same reference set |
| **Custom metrics plugin** | Allow users to register scoring functions via config |

---

## For Future Developers

### How to add a new scoring algorithm

1. Open `app/scoring.py`
2. Add your function:

```python
def my_new_metric(a: str, b: str) -> float:
    """Your custom similarity metric."""
    # Your logic here
    return similarity_value
```

3. Update `compute_score()` to include it:

```python
# In the partial match section:
jaccard = jaccard_score(norm_ref, norm_model)
seq_ratio = sequence_matcher_score(norm_ref, norm_model)
my_metric = my_new_metric(norm_ref, norm_model)
best_score = max(jaccard, seq_ratio, my_metric)
```

4. No changes needed to `models.py` or `routes.py` — the architecture is plug-and-play.

### Key architectural principles

- **Scoring is pure** — no side effects, no state, no I/O. Easy to test.
- **Models are strict** — Pydantic rejects bad input before it reaches your logic.
- **Routes are thin** — they orchestrate, they don't compute.
- **Tests are comprehensive** — property-based tests catch edge cases humans miss.

### Running in production

```bash
# With multiple workers
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4

# Or with gunicorn
pip install gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker
```

---

## License

MIT
