"""Priority contract for the isolated FM9G Route-B scheduler candidate."""


def request_priority_from_data(request_data):
    """Return the supported request priority (0=normal, 1=high).

    Missing priority preserves the existing default-FIFO behavior. Rejecting
    other values avoids silently interpreting arbitrary client data.
    """
    if not request_data or "priority" not in request_data:
        return 0
    value = request_data["priority"]
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError("priority must be integer 0 (normal) or 1 (high)")
    return value
