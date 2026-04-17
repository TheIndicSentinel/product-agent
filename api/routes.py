"""
API route definitions for the Product Agent.
Handles incoming requests to process product titles through the agent orchestrator.
"""
import logging

from fastapi import APIRouter, HTTPException, status

from app.schemas import AgentRequest, AgentResponse
from app.services import process_title

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/run-agent", response_model=AgentResponse)
def run_agent_endpoint(request: AgentRequest) -> AgentResponse:
    """
    Orchestrates the processing of a product title.
    Decides between categorization, summarization, and attribute parsing.
    Returns structured results after validation.
    """
    try:
        return process_title(request)
    except ValueError as exc:
        # Expected validation errors (e.g., empty title)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        # Unexpected system failures
        logger.exception("Unexpected error during agent execution")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}")
