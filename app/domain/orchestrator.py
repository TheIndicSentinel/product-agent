"""
Agent orchestrator for processing product titles.
Contains the logic for task inference and the iterative validation loop.
"""
import logging
from typing import Any, Optional

from app.domain.interfaces import SupportsDeterministicFallback, Task, ToolInterface
from app.domain.validation import OutputValidator

logger = logging.getLogger(__name__)

# Heuristics for task inference: Mapping keywords to specific agent tasks
_TASK_HINTS = {
    Task.PARSE_ATTRIBUTES: [
        "spec", "specs", "specification", "attribute", "attributes",
        "detail", "details", "feature", "features", "material",
        "dimension", "weight", "colour", "color", "size",
    ],
    Task.SUMMARIZE: [
        "summarize", "summarise", "summary", "describe", "description",
        "about", "explain", "overview", "what is",
    ],
}

# Indicators for attribute-rich titles (units, dimensions, etc.)
_ATTR_HINTS = ("with", "featuring", "includes", "inch", "cm", "mm", "kg", "gb", "tb", "mah", "w", "hz", "mp")


def infer_task(title: str) -> Task:
    """
    Heuristic-based entry point for deciding the appropriate task for a given product title.
    
    Priority:
    1. Direct keyword matches (e.g., "summary", "specs").
    2. Pattern recognition (e.g., presence of units and digits implies attribute parsing).
    3. Length-based (long titles imply summarization).
    4. Default: Categorization.
    """
    lower = title.lower()

    # Rule 1: Check for explicit task keywords
    for task, keywords in _TASK_HINTS.items():
        if any(kw in lower for kw in keywords):
            return task

    # Rule 2: Detect technical/spec-heavy titles based on units and separators
    separators = sum(lower.count(ch) for ch in [",", "/", "|", ":", " - "])
    has_units = any(token in lower for token in _ATTR_HINTS)
    has_digit = any(ch.isdigit() for ch in lower)
    
    if (has_units and has_digit) or separators >= 2:
        return Task.PARSE_ATTRIBUTES

    # Rule 3: Long descriptive titles likely need summarization
    words = lower.split()
    if len(words) >= 10:
        return Task.SUMMARIZE
        
    descriptive_terms = ("ideal for", "designed for", "perfect for", "best for")
    if any(term in lower for term in descriptive_terms):
        return Task.SUMMARIZE

    # Rule 4: Default to categorization for short, simple titles
    return Task.CATEGORIZE


class TitleProcessingAgent:
    """
    Orchestrates the execution of product title tasks.
    Supports multi-attempt execution with optional deterministic fallbacks on failure.
    """
    def __init__(self, handlers: list[ToolInterface], validator: OutputValidator, max_attempts: int = 3) -> None:
        if not handlers:
            raise ValueError("Need at least one handler.")
        self._handlers = {h.name: h for h in handlers}
        self._validator = validator
        self._max_attempts = max_attempts

    def run(self, product_title: str) -> dict[str, Any]:
        """
        Executes the agent loop:
        1. Infer task from title.
        2. Select appropriate handler.
        3. Run handler and validate output iteratively.
        4. Apply fallbacks if validation fails across multiple attempts.
        """
        title = product_title.strip()
        if not title:
            raise ValueError("product_title is empty.")

        task = infer_task(title)
        handler = self._handlers.get(task.value)
        if not handler:
            raise ValueError(f"No handler for task '{task.value}'.")

        output: dict[str, Any] = {}
        is_valid = False
        completion_reason = "max_attempts_reached"

        for attempt in range(1, self._max_attempts + 1):
            logger.info(f"[attempt {attempt}] running {task.value}")
            output = handler.run(title)
            is_valid, reason = self._validator.validate(task.value, output)
            
            if is_valid:
                completion_reason = f"validated_on_attempt_{attempt}"
                break

            # Self-correction: If we've failed twice on categorization, try the local keyword-based fallback
            if attempt >= 2 and task == Task.CATEGORIZE and isinstance(handler, SupportsDeterministicFallback):
                logger.info("Triggering deterministic fallback for categorization")
                output = handler.run_mock(title)
                is_valid, _ = self._validator.validate(task.value, output)
                if is_valid:
                    completion_reason = "local_keywords_fallback"
                    break

        return {
            "task": task.value,
            "handler": handler.name,
            "output": output,
            "is_valid": is_valid,
            "completion_reason": completion_reason,
        }
