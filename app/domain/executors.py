"""
Execution layer for agent tasks.
Implements specific handlers for summarization, categorization, and attribute parsing.
Each handler attempts to use an LLM first and falls back to deterministic logic if the LLM is unavailable or fails.
"""
import json
import logging
import re
from typing import Any, Optional

from app.core.config import get_settings
from app.domain.interfaces import Task, ToolInterface, ToolOutput
from app.domain.llm_client import generate_text

logger = logging.getLogger(__name__)


def _try_llm(system: str, user: str) -> Optional[str]:
    """
    Attempts to call the configured LLM.
    Returns None if no API keys are configured or if the call fails.
    """
    settings = get_settings()
    if not (settings.llm_api_key or settings.openrouter_api_key or settings.openai_api_key):
        return None
    
    result = generate_text(system=system, user=user, settings=settings)
    if result is None:
        logger.warning("LLM call failed, triggered local fallback")
    return result


# Keyword mapping for local (mock) categorization fallback
_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Electronics": [
        "phone", "laptop", "headphone", "camera", "tablet", "speaker",
        "monitor", "keyboard", "mouse", "cable", "charger", "tv",
        "television", "audio", "wireless", "bluetooth", "smartwatch",
    ],
    "Clothing": ["shirt", "trouser", "dress", "jacket", "shoe", "sneaker", "boot", "coat", "jeans", "hoodie", "sock", "hat", "cap"],
    "Food & Beverage": [
        "coffee", "tea", "juice", "snack", "chocolate", "protein",
        "supplement", "cereal", "sauce", "oil", "vinegar", "honey",
    ],
    "Home & Garden": ["sofa", "chair", "table", "lamp", "mattress", "pillow", "curtain", "shelf", "plant", "tool", "drill", "vacuum"],
    "Sports": ["running", "yoga", "gym", "cycling", "football", "basketball", "tennis", "swim", "fitness", "dumbbell", "treadmill"],
    "Beauty & Health": [
        "moisturiser", "moisturizer", "serum", "shampoo", "conditioner",
        "sunscreen", "lipstick", "perfume", "vitamin", "collagen",
    ],
}


class SummaryGenerator(ToolInterface):
    """
    Generates a concise product summary.
    LLM: Uses a copywriting prompt.
    Mock: Creates a standard sentence using the brand name.
    """
    @property
    def name(self) -> str:
        return Task.SUMMARIZE.value

    def run(self, product_title: str) -> ToolOutput:
        """Executes the summarization task."""
        result = _try_llm(
            "You are a concise product copywriter. "
            "Write one clear, informative sentence summarising the product for a customer.",
            product_title,
        )
        if result:
            return {"summary": result, "source": "llm"}

        # Local fallback: Basic template-based summary
        words = product_title.split()
        brand = words[0] if words else "This product"
        rest = " ".join(words[1:]) if len(words) > 1 else product_title
        summary = (
            f"{brand} offers {rest.lower()}, designed to deliver reliable "
            "performance and everyday value."
        )
        return {"summary": summary, "source": "mock"}


class CategoryClassifier(ToolInterface):
    """
    Classifies a product into predefined categories.
    LLM: Directly asks for the category name.
    Mock: Uses keyword matching against _CATEGORY_KEYWORDS.
    """
    _CATEGORIES: list[str] = list(_CATEGORY_KEYWORDS.keys()) + ["Other"]

    @property
    def name(self) -> str:
        return Task.CATEGORIZE.value

    def run(self, product_title: str) -> ToolOutput:
        """Executes the categorization task."""
        result = _try_llm(
            f"Classify the product into exactly one of these categories: {', '.join(self._CATEGORIES)}. "
            "Reply with only the category name, nothing else.",
            product_title,
        )
        if result:
            category = next((c for c in self._CATEGORIES if c.lower() == result.lower()), "Other")
            return {"category": category, "confidence": "high", "source": "llm"}
        return self.run_mock(product_title)

    def run_mock(self, product_title: str) -> ToolOutput:
        """Deterministic keyword-based classification fallback."""
        lower = product_title.lower()
        for category, keywords in _CATEGORY_KEYWORDS.items():
            if any(kw in lower for kw in keywords):
                return {"category": category, "confidence": "medium", "source": "mock"}
        return {"category": "Other", "confidence": "low", "source": "mock"}


class AttributeParser(ToolInterface):
    """
    Parses specific attributes (brand, model, color, etc.) from the title.
    LLM: Requests a structured JSON response.
    Mock: Uses regular expressions and keyword lists.
    """
    @property
    def name(self) -> str:
        return Task.PARSE_ATTRIBUTES.value

    def run(self, product_title: str) -> ToolOutput:
        """Executes the attribute parsing task."""
        result = _try_llm(
            "Extract product attributes from the title. "
            "Return a flat JSON object with keys: brand, type, model, colour, size, material. "
            "Use null for any attribute that cannot be determined. "
            "Return only valid JSON and no markdown.",
            product_title,
        )
        if result:
            try:
                # Clean markdown blocks if the LLM ignored instructions
                clean = re.sub(r"```[a-z]*\n?", "", result).strip()
                attributes = json.loads(clean)
                return {"attributes": attributes, "source": "llm"}
            except json.JSONDecodeError:
                logger.warning("LLM returned garbage JSON; falling back to regex")

        # Local fallback: Regex and keyword extraction
        words = product_title.split()
        attributes: dict[str, Any] = {
            "brand": words[0] if words else None,
            "type": words[-1] if len(words) > 1 else None,
            "model": self._extract_model(product_title),
            "colour": self._extract_colour(product_title),
            "size": self._extract_size(product_title),
            "material": None,
        }
        return {"attributes": attributes, "source": "mock"}

    @staticmethod
    def _extract_model(title: str) -> Optional[str]:
        """Recognizes typical model number patterns (alphanumeric sequences)."""
        match = re.search(r"\b([A-Z]{1,4}[-\s]?\d{2,6}[A-Z0-9]*)\b", title)
        return match.group(1) if match else None

    _COLOURS = [
        "black", "white", "silver", "grey", "gray", "red", "blue", "green",
        "yellow", "gold", "rose", "pink", "navy", "beige", "brown", "orange",
    ]

    @classmethod
    def _extract_colour(cls, title: str) -> Optional[str]:
        """Matches title against a list of common product colors."""
        lower = title.lower()
        return next((c.capitalize() for c in cls._COLOURS if c in lower), None)

    _SIZES = ["xs", "s", "m", "l", "xl", "xxl", "small", "medium", "large", "mini", "plus", "pro", "max", "lite"]

    @classmethod
    def _extract_size(cls, title: str) -> Optional[str]:
        """Detects size indicators using word boundaries."""
        lower = title.lower()
        return next((s.upper() for s in cls._SIZES if re.search(rf"\b{s}\b", lower)), None)
