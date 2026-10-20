# Shared annotation categories; order defines the severity vector from levels_of().
CATEGORIES = [
    "individuals",
    "groups",
    "religion_creed",
    "race_ethnicity",
    "politics",
]

# Per-category evidence: judged text spans plus rationale, untied to severity levels.
_DEBUG_ENTRY_SCHEMA = {
    "type": "object",
    "properties": {
        "targets": {
            "type": "array",
            "items": {"type": "string"},
        },
        "reason": {"type": "string"},
    },
    "required": ["targets", "reason"],
    "additionalProperties": False,
}

# Response schema: categories are severity 0..3; debug must cover all five even when zero.
TARGET_SCHEMA = {
    "type": "object",
    "properties": {
        **{
            category: {"type": "integer", "enum": [0, 1, 2, 3]}
            for category in CATEGORIES
        },
        "debug": {
            "type": "object",
            "properties": {
                category: _DEBUG_ENTRY_SCHEMA
                for category in CATEGORIES
            },
            "required": list(CATEGORIES),
            "additionalProperties": False,
        },
        "needs_review": {"type": "boolean"},
    },
    "required": [*CATEGORIES, "debug", "needs_review"],
    "additionalProperties": False,
}

# Canonical top-level key set: responses must match it exactly.
TARGET_KEYS = set(TARGET_SCHEMA["required"])


def validate_result(result):
    # Validate and normalise in place; returns the same dict for chaining.
    if not isinstance(result, dict):
        raise ValueError("response must be a JSON object")

    # Exact key match: rejects both missing fields and model-added extras.
    if set(result) != TARGET_KEYS:
        missing = sorted(TARGET_KEYS - set(result))
        extra = sorted(set(result) - TARGET_KEYS)
        raise ValueError(
            f"schema keys differ; missing={missing}, extra={extra}"
        )

    for category in CATEGORIES:
        value = result[category]
        # bool is an int subclass, so reject it explicitly before the range check.
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in (0, 1, 2, 3)
        ):
            raise ValueError(
                f"{category} must be an integer in 0..3"
            )

    # Debug evidence is required for every category, not just the positive ones.
    debug = result["debug"]
    if not isinstance(debug, dict) or set(debug) != set(CATEGORIES):
        raise ValueError(
            "debug must contain exactly the five categories"
        )

    for category in CATEGORIES:
        item = debug[category]
        if not isinstance(item, dict) or set(item) != {
            "targets",
            "reason",
        }:
            raise ValueError(
                f"debug.{category} must have targets and reason"
            )

        targets = item["targets"]
        if not isinstance(targets, list) or not all(
            isinstance(target, str) for target in targets
        ):
            raise ValueError(
                f"debug.{category}.targets must be an array of strings"
            )

        cleaned = []
        # Normalise spans: strip whitespace, drop empties, keep first occurrence.
        for target in targets:
            target = target.strip()
            if target and target not in cleaned:
                cleaned.append(target)
        item["targets"] = cleaned

        if not isinstance(item["reason"], str):
            raise ValueError(
                f"debug.{category}.reason must be a string"
            )
        item["reason"] = item["reason"].strip()

    if not isinstance(result["needs_review"], bool):
        raise ValueError("needs_review must be a boolean")

    return result


def clean_annotation(annotation):
    # Coerce a possibly partial annotation to canonical shape; missing categories default to 0.
    return {
        **{
            category: int(annotation.get(category, 0))
            for category in CATEGORIES
        },
        "debug": annotation.get("debug", {}),
        "needs_review": bool(annotation.get("needs_review", False)),
    }


def levels_of(annotation):
    # Fixed-order severity vector used as the model target; missing = 0.
    return tuple(
        int(annotation.get(category, 0)) for category in CATEGORIES
    )
