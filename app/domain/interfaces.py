from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Protocol, runtime_checkable

ToolOutput = dict[str, Any]


class Task(str, Enum):
    SUMMARIZE = "summarize"
    CATEGORIZE = "classify"
    PARSE_ATTRIBUTES = "extract_attributes"


class ToolInterface(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Machine-friendly task ID."""
        ...

    @abstractmethod
    def run(self, product_title: str) -> ToolOutput:
        """Process title and return structured dict."""
        ...


@runtime_checkable
class SupportsDeterministicFallback(Protocol):
    def run_mock(self, product_title: str) -> ToolOutput:
        """Fallback logic for when LLMs are down or flaky."""
        ...
