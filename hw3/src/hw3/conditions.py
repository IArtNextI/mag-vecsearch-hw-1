"""Conversion of the ``conditions`` from ``tests.jsonl`` to Qdrant filters."""

from typing import Any

from qdrant_client import models

CLAUSES = {"and": "must", "or": "should"}


def build_filter(conditions: dict[str, Any]) -> models.Filter | None:
    """Build the filter exactly as it is given, without simplifying single conditions.

    ``{"and": [{"a": {"range": {"gt": 1}}}]}`` becomes ``Filter(must=[FieldCondition(...)])``.
    Empty conditions mean a search without a filter.
    """
    if not conditions:
        return None
    unknown = conditions.keys() - CLAUSES.keys()
    if unknown:
        raise ValueError(f"unknown clauses: {sorted(unknown)}")
    return models.Filter(
        **{
            CLAUSES[name]: [_condition(item) for item in items]
            for name, items in conditions.items()
        }
    )


def _condition(item: dict[str, Any]) -> models.Condition:
    if item.keys() <= CLAUSES.keys():
        nested = build_filter(item)
        if nested is None:
            raise ValueError("an empty condition inside a clause")
        return nested
    ((field, expression),) = item.items()
    ((kind, value),) = expression.items()
    match kind:
        case "range":
            return models.FieldCondition(key=field, range=models.Range(**value))
        case "match":
            return models.FieldCondition(key=field, match=models.MatchValue(**value))
        case _:
            raise ValueError(f"unknown condition {kind!r} for {field!r}")
