# Product Agent

A lightweight, robust AI agent for product title processing. It automatically decides whether to summarize, classify, or extract attributes from a title using a combination of LLM logic and deterministic regex fallbacks.

## Project Structure

```text
app/
├── domain/
│   ├── interfaces.py   # Core abstractions (Task, ToolInterface)
│   ├── executors.py    # Tool implementations (LLM + Regex fallbacks)
│   ├── orchestrator.py # Routing logic & attempt/retry loop
│   └── validation.py   # Schemas and quality checks
├── core/
│   └── config.py       # Pydantic settings
├── schemas.py          # API Pydantic models
└── services.py         # App glue; entry point for the agent
api/
└── routes.py           # FastAPI endpoints
main.py                 # App entry point
```

## Setup & Run

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure**:
   Copy `.env.example` to `.env`. If you leave LLM keys blank, the agent runs in **mock/local mode** using keyword-based heuristics.

3. **Launch**:
   ```bash
   uvicorn main:app --reload
   ```

Check it out at `http://localhost:8000`.

## How it Works

The agent uses a "hybrid" approach:
- **Routing**: Inferred via keywords (e.g., "specs" -> extract) or title length/complexity.
- **Execution**: Tries the configured LLM provider (OpenRouter, OpenAI, etc.).
- **Validation**: If the LLM returns bad JSON or invalid categories, the agent retries or falls back to local regex/keyword matching to guarantee a result.

## API Usage

`POST /api/run-agent`
```json
{ "product_title": "Nike Air Max 2024 - Blue/White" }
```

Response:
```json
{
  "task": "classify",
  "handler": "classify",
  "output": { "category": "Clothing", "confidence": "high" },
  "is_valid": true,
  "completion_reason": "validated_on_attempt_1"
}
```
