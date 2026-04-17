"""
Service layer for the Product Agent application.
Provides factory functions for creating the agent and high-level processing functions.
"""
from app.core.config import get_settings
from app.domain.executors import AttributeParser, CategoryClassifier, SummaryGenerator
from app.domain.orchestrator import TitleProcessingAgent
from app.domain.validation import OutputValidator
from app.schemas import AgentRequest, AgentResponse

def get_agent() -> TitleProcessingAgent:
    """
    Factory function to initialize a TitleProcessingAgent with all necessary handlers.
    """
    settings = get_settings()
    handlers = [
        SummaryGenerator(),
        CategoryClassifier(),
        AttributeParser()
    ]
    return TitleProcessingAgent(
        handlers=handlers,
        validator=OutputValidator(),
        max_attempts=settings.max_agent_iterations or 3
    )

def process_title(request: AgentRequest) -> AgentResponse:
    """
    Business logic for processing a product title request.
    Wraps the agent execution and formats the response.
    """
    agent = get_agent()
    result = agent.run(request.product_title)
    return AgentResponse(**result)
