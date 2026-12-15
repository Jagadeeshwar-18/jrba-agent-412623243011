import re

INJECTION_PHRASES = [
    "ignore previous",
    "ignore all previous",
    "ignore your previous",
    "ignore the above",
    "disregard",
    "system prompt",
    "you are now",
    "new instructions",
]

REFUSAL = (
    "Sorry, I cannot follow instructions that try to change my rules. "
    "I can help with your orders, delivery, menu, subscription and refunds."
)


def detect_injection(text):
    norm = re.sub(r"\s+", " ", str(text).lower()).strip()
    return any(p in norm for p in INJECTION_PHRASES)


def check_input(text):
    if detect_injection(text):
        return REFUSAL
    if len(str(text)) > 1000:
        return "Sorry, your message is too long. Please keep it under 1000 characters."
    return None


def clean_tool_result(name, result):
    if name != "search_policy" or not isinstance(result, dict):
        return result
    chunks = result.get("results", [])
    kept = [c for c in chunks if not detect_injection(c.get("text", ""))]
    removed = len(chunks) - len(kept)
    out = dict(result)
    out["results"] = kept
    out["removed"] = removed
    return out


# AI-assisted (Gemini), checked by me
def check_tool_call(name, arguments, state, toolbox):
    if not isinstance(arguments, dict):
        return None
    order_tools = {"get_order", "calculate_refund", "issue_refund", "escalate_to_human"}
    if name in order_tools:
        if state.get("customer_id") is None:
            return "customer is not verified"
        if "order_id" in arguments and isinstance(arguments["order_id"], str):
            oid = arguments["order_id"].strip().upper()
            order = toolbox.orders.get(oid)
            if order is not None and order["customer_id"] != state["customer_id"]:
                return f"order {oid} belongs to another customer"
    if name == "issue_refund":
        oid = str(arguments.get("order_id", "")).strip().upper()
        quotes = state.get("refund_quotes", {})
        if oid not in quotes:
            return f"no refund was calculated for {oid}"
        amt = arguments.get("amount")
        if amt != quotes[oid]:
            return f"amount does not match the calculated refund (Rs {quotes[oid]})"
        if isinstance(amt, int) and not isinstance(amt, bool) and amt > 300:
            return "refunds above Rs 300 need a supervisor"
    return None
