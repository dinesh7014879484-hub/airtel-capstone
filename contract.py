"""Part E1: Single-source extraction contract, prompt builder, strict parser, and checker."""
import json

CONTRACT = {
    "reasoning": {"type": "str", "required": True, "rule": "string (one sentence)"},
    "customer_name": {"type": "str_or_null", "required": True, "rule": "string or null"},
    "product": {"type": "str_or_null", "required": True, "rule": "string or null"},
    "issue_type": {
        "type": "enum",
        "required": True,
        "allowed": ["billing", "technical", "cancellation", "other"],
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "required": True,
        "allowed": ["urgent", "normal", "low"],
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "required": True, "rule": "boolean"},
    "amount_inr": {"type": "number_or_null", "required": True, "rule": "number or null (a boolean is not a number)"},
}


def clean_for_prompt(text):
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_spec = {k: v["rule"] for k, v in CONTRACT.items()}
    parts = [
        "Write only valid JSON following this contract",
        "CONTRACT: " + json.dumps(contract_spec),
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw):
    if not isinstance(raw, str):
        raise ValueError("Response is not a string")
    stripped = raw.strip()
    if stripped.startswith("```"):
        raise ValueError("Response wrapped in code fence")
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Response is not a JSON object")
    return obj


def check(result):
    problems = []
    if not isinstance(result, dict):
        return ["result_not_dict"]

    for key, spec in CONTRACT.items():
        if spec.get("required", False) and key not in result:
            problems.append(f"missing:{key}")
            continue
        val = result[key]
        kind = spec["type"]

        if kind == "str":
            if not isinstance(val, str):
                problems.append(f"type:{key}")
        elif kind == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"type:{key}")
        elif kind == "bool":
            if not isinstance(val, bool):
                problems.append(f"type:{key}")
        elif kind == "number_or_null":
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                problems.append(f"type:{key}")
        elif kind == "enum":
            allowed = spec["allowed"]
            if not isinstance(val, str):
                problems.append(f"type:{key}")
            elif val not in allowed:
                problems.append(f"allowed:{key}")

    return problems
