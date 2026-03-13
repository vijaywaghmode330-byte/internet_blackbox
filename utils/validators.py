"""Shared input validation helpers."""


def validate_text_input(body: dict, field: str = "text", min_len: int = 3, max_len: int = 10000):
    """
    Validate a required text field in a JSON request body.
    Returns an error string if invalid, or None if valid.
    """
    if not body:
        return "Request body is required (JSON)"
    if field not in body:
        return f"'{field}' field is required"
    value = body[field]
    if not isinstance(value, str):
        return f"'{field}' must be a string"
    if not value.strip():
        return f"'{field}' must not be empty"
    if len(value.strip()) < min_len:
        return f"'{field}' must be at least {min_len} characters"
    if len(value) > max_len:
        return f"'{field}' must not exceed {max_len} characters"
    return None