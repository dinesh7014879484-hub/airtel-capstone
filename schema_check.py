"""Part A, Task 4: Schema validation without normalising raw values."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing(value):
    if value is None:
        return True
    return str(value).strip() in MISSING_TOKENS


def safe_int(value):
    try:
        return int(value), True
    except (TypeError, ValueError):
        return None, False


def safe_float(value):
    try:
        return float(value), True
    except (TypeError, ValueError):
        return None, False


def validate_record(record, schema=SCHEMA):
    """Return a list of (field, rule) pairs violated by record."""
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field)

        if is_missing(raw_val):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        parsed = raw_val
        if expected_type == "int":
            parsed, ok = safe_int(raw_val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            parsed, ok = safe_float(raw_val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "str":
            parsed = str(raw_val)

        if "min" in rules and parsed < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and parsed > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and parsed not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations
