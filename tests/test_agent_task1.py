import unittest
from typing import Any

from app.domain.executors import AttributeParser, CategoryClassifier, SummaryGenerator
from app.domain.interfaces import ToolInterface
from app.domain.orchestrator import TitleProcessingAgent
from app.domain.validation import OutputValidator


class InvalidSummaryGenerator(ToolInterface):
    @property
    def name(self) -> str:
        return "summarize"

    def run(self, product_title: str) -> dict[str, Any]:
        return {"summary": ""}


class BrokenClassifier(ToolInterface):
    @property
    def name(self) -> str:
        return "classify"

    def run(self, product_title: str) -> dict[str, Any]:
        return {"category": "not-a-real-category"}

    def run_mock(self, product_title: str) -> dict[str, Any]:
        return {"category": "Other", "confidence": "low", "source": "mock"}


class TitleProcessingAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = OutputValidator()
        self.handlers = [SummaryGenerator(), CategoryClassifier(), AttributeParser()]

    def test_routes_to_parse_attributes_for_spec_heavy_title(self) -> None:
        agent = TitleProcessingAgent(handlers=self.handlers, validator=self.validator, max_attempts=2)

        result = agent.run("Apple iPhone 15 Pro 256GB, 6.1 inch, Blue")

        self.assertEqual(result["task"], "extract_attributes")
        self.assertEqual(result["handler"], "extract_attributes")
        self.assertTrue(result["is_valid"])

    def test_routes_to_summarize_for_descriptive_title(self) -> None:
        agent = TitleProcessingAgent(handlers=self.handlers, validator=self.validator, max_attempts=2)

        result = agent.run(
            "Premium wireless earbuds designed for daily commute with long battery life and clear calls"
        )

        self.assertEqual(result["task"], "summarize")
        self.assertEqual(result["handler"], "summarize")
        self.assertTrue(result["is_valid"])

    def test_routes_to_categorize_for_simple_title(self) -> None:
        agent = TitleProcessingAgent(handlers=self.handlers, validator=self.validator, max_attempts=2)

        result = agent.run("Nike Running Shoe")

        self.assertEqual(result["task"], "classify")
        self.assertEqual(result["handler"], "classify")
        self.assertTrue(result["is_valid"])

    def test_completion_reason_when_validates_early(self) -> None:
        agent = TitleProcessingAgent(handlers=self.handlers, validator=self.validator, max_attempts=2)

        result = agent.run("Nike Running Shoe")

        self.assertEqual(result["completion_reason"], "validated_on_attempt_1")

    def test_completion_reason_when_max_attempts_reached(self) -> None:
        agent = TitleProcessingAgent(
            handlers=[InvalidSummaryGenerator()],
            validator=self.validator,
            max_attempts=2,
        )

        result = agent.run("summary for this product")

        self.assertEqual(result["task"], "summarize")
        self.assertFalse(result["is_valid"])
        self.assertEqual(result["completion_reason"], "max_attempts_reached")

    def test_categorize_fallback_after_repeated_validation_failures(self) -> None:
        agent = TitleProcessingAgent(
            handlers=[BrokenClassifier()],
            validator=self.validator,
            max_attempts=3,
        )

        result = agent.run("Plain product title")

        self.assertEqual(result["task"], "classify")
        self.assertTrue(result["is_valid"])
        self.assertEqual(result["completion_reason"], "local_keywords_fallback")

    def test_validator_rejects_unknown_category(self) -> None:
        is_valid, _ = self.validator.validate("classify", {"category": "Unknown"})
        self.assertFalse(is_valid)


if __name__ == "__main__":
    unittest.main()
