from typing import Any
from app.domain.interfaces import Task

_CATEGORIES = {
    "Electronics", "Clothing", "Food & Beverage", "Home & Garden", "Sports", "Beauty & Health", "Other"
}
_CATEGORIES_LOWER = {c.lower() for c in _CATEGORIES}
_EXPECTED_ATTRS = {"brand", "type", "model", "colour", "size", "material"}

class OutputValidator:
    def validate(self, task: str, output: dict[str, Any]) -> tuple[bool, str]:
        try:
            task_enum = Task(task)
        except ValueError:
            return False, f"Unknown task: '{task}'"

        if task_enum == Task.SUMMARIZE:
            return self._validate_summarize(output)
        if task_enum == Task.CATEGORIZE:
            return self._validate_categorize(output)
        if task_enum == Task.PARSE_ATTRIBUTES:
            return self._validate_parse_attributes(output)
        return False, "Unsupported task"

    def _validate_summarize(self, output: dict[str, Any]) -> tuple[bool, str]:
        summary = output.get("summary")
        if not summary or not isinstance(summary, str):
            return False, "Empty summary"
        if len(summary.split()) < 3:
            return False, "Summary too short"
        return True, "OK"

    def _validate_categorize(self, output: dict[str, Any]) -> tuple[bool, str]:
        cat = output.get("category")
        if not cat:
            return False, "Empty category"
        if cat.strip().lower() not in _CATEGORIES_LOWER:
            return False, "Invalid category"
        return True, "OK"

    def _validate_parse_attributes(self, output: dict[str, Any]) -> tuple[bool, str]:
        attrs = output.get("attributes")
        if not isinstance(attrs, dict) or not attrs:
            return False, "Attributes error"
        
        missing = _EXPECTED_ATTRS.difference(attrs.keys())
        if missing:
            return False, f"Missing: {missing}"
            
        if all(v is None for v in attrs.values()):
            return False, "Empty attribute set"
            
        return True, "OK"
