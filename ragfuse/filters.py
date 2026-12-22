# ragfuse/filters.py
"""
One metadata filter language for every vector store.

Chroma and Pinecone already speak this operator style natively; the Weaviate
store translates it. Filters are normalized before any store sees them, so a
filter means the same thing whichever database is configured.

Accepted input:
    {"source": "a.txt"}                         equals
    {"chunk_index": {"$gt": 2}}                 $eq $ne $gt $gte $lt $lte
    {"source": {"$in": ["a.txt", "b.txt"]}}     $in $nin
    {"$and": [...]}, {"$or": [...]}             nestable
    {"source": "a.txt", "chunk_index": 0}       several keys mean AND
    {"source": {"in": [...]}}                   1.0 Weaviate spelling of $in

Normalized output is None, a single {field: {"$op": value}}, or
{"$and" | "$or": [two or more normalized filters]}.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

COMPARISONS = {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte"}
RANGES = {"$gt", "$gte", "$lt", "$lte"}
MEMBERSHIP = {"$in", "$nin"}
OPERATORS = COMPARISONS | MEMBERSHIP
LOGICAL = {"$and", "$or"}
_LEGACY = {"in": "$in"}


class FilterError(ValueError):
    """A metadata filter that no store can run."""


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, bool)) or _is_number(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _combine(op: str, parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    return parts[0] if len(parts) == 1 else {op: parts}


def _condition(field: str, op: str, value: Any) -> Dict[str, Any]:
    op = _LEGACY.get(op, op)
    if op not in OPERATORS:
        raise FilterError(
            f"Unsupported filter operator {op!r} on {field!r}. "
            f"Use one of: {', '.join(sorted(OPERATORS))}."
        )
    if op in MEMBERSHIP:
        if not isinstance(value, list) or not value or not all(_is_scalar(v) for v in value):
            raise FilterError(f"{op} on {field!r} needs a non-empty list of strings, numbers or booleans.")
        if any(isinstance(v, float) for v in value):  # Chroma and Weaviate refuse [1, 2.5]
            value = [float(v) if _is_number(v) else v for v in value]
    elif op in RANGES:
        if not _is_number(value):
            raise FilterError(f"{op} on {field!r} needs a number.")
    elif not _is_scalar(value):
        raise FilterError(f"{op} on {field!r} needs a string, number or boolean.")
    return {field: {op: value}}


def _field(field: str, spec: Any) -> List[Dict[str, Any]]:
    if not isinstance(field, str) or not field:
        raise FilterError("Every filter field needs a non-empty name.")
    if field.startswith("$"):
        raise FilterError(f"Unknown filter operator {field!r}. Use $and or $or to combine filters.")
    if isinstance(spec, Mapping):
        if not spec:
            raise FilterError(f"Filter on {field!r} has no condition.")
        if not all(isinstance(k, str) and (k.startswith("$") or k in _LEGACY) for k in spec):
            raise FilterError(
                f"Filter on {field!r} must be a value or an operator object like {{\"$gt\": 1}}."
            )
        return [_condition(field, op, value) for op, value in spec.items()]
    if not _is_scalar(spec):
        raise FilterError(f"Filter on {field!r} needs a string, number, boolean or operator object.")
    return [{field: {"$eq": spec}}]


def _node(filters: Mapping[str, Any]) -> Dict[str, Any]:
    parts: List[Dict[str, Any]] = []
    for key, value in filters.items():
        if key in LOGICAL:
            if not isinstance(value, list) or not value:
                raise FilterError(f"{key} needs a non-empty list of filters.")
            children = []
            for child in value:
                if not isinstance(child, Mapping) or not child:
                    raise FilterError(f"Every item in {key} must be a non-empty filter object.")
                children.append(_node(child))
            parts.append(_combine(key, children))
        else:
            parts.extend(_field(key, value))
    return _combine("$and", parts)


def normalize(filters: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Validate a filter and return it in the one shape every store accepts."""
    if filters is None:
        return None
    if not isinstance(filters, Mapping):
        raise FilterError("Filters must be a JSON object, for example {\"source\": \"a.txt\"}.")
    if not filters:
        return None
    return _node(filters)
