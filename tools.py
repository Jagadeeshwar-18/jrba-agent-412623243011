import csv
import json
import os
from rag import PolicySearch

# AI-assisted (Gemini), checked by me
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up one order: items, amount, status and how late it was.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order id such as KTS1004"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_pincode",
            "description": "Check whether Kurinji Tiffin Service delivers to a 6-digit pincode and return the delivery fee.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pincode": {"type": "string", "description": "6-digit Coimbatore pincode such as 641004"}
                },
                "required": ["pincode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search KTS policy documents for rules on refunds, delivery areas, menu, subscriptions or allergens.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search question or keywords"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": "Calculate eligible refund amount and whether supervisor approval is needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order id such as KTS1004"},
                    "reason": {
                        "type": "string",
                        "description": "Refund reason",
                        "enum": ["late", "quality", "wrong_item"],
                    },
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue an approved refund for an order and return the refund reference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order id such as KTS1013"},
                    "amount": {"type": "integer", "description": "Refund amount in rupees"},
                },
                "required": ["order_id", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Create a human supervisor escalation ticket for high-value refunds or complex issues.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order id such as KTS1004"},
                    "summary": {"type": "string", "description": "Short summary of the customer issue"},
                },
                "required": ["order_id", "summary"],
            },
        },
    },
]

_TOOL_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


def _to_minutes(hhmm):
    h, m = map(int, hhmm.strip().split(":"))
    return h * 60 + m


class Toolbox:
    def __init__(self, data_dir="data", docs_dir="docs"):
        self.orders = {}
        with open(os.path.join(data_dir, "orders.csv"), "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                self.orders[row["order_id"].strip().upper()] = row
        self.zones = {}
        with open(os.path.join(data_dir, "zones.csv"), "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                self.zones[row["pincode"].strip()] = row
        self.search = PolicySearch(docs_dir)
        self.refunds = []
        self.escalations = []

    def get_order(self, order_id):
        oid = str(order_id).strip().upper()
        if oid not in self.orders:
            return {"error": f"order {oid} not found"}
        row = self.orders[oid]
        deliv = row.get("delivered_time", "").strip() or None
        late_min = None
        if deliv is not None:
            late_min = _to_minutes(deliv) - _to_minutes(row["promised_time"])
        return {
            "order_id": oid,
            "customer_id": row["customer_id"],
            "items": row["items"],
            "payment": row["payment"],
            "status": row["status"],
            "promised_time": row["promised_time"],
            "amount": int(row["amount"]),
            "delivered_time": deliv,
            "late_minutes": late_min,
        }

    def check_pincode(self, pincode):
        pc = str(pincode).strip()
        if not (len(pc) == 6 and pc.isdigit()):
            return {"error": "pincode must have 6 digits"}
        if pc not in self.zones:
            return {"pincode": pc, "area": None, "serviceable": False, "delivery_fee": None}
        row = self.zones[pc]
        serviceable = row["serviceable"].strip().lower() == "true"
        fee = int(row["delivery_fee"]) if serviceable else None
        return {
            "pincode": pc,
            "area": row["area"],
            "serviceable": serviceable,
            "delivery_fee": fee,
        }

    def search_policy(self, query):
        return {"query": query, "results": self.search.search(query, k=3)}

    def calculate_refund(self, order_id, reason):
        order = self.get_order(order_id)
        if "error" in order:
            return order
        if order["status"] != "Delivered":
            return {"error": f"order {order['order_id']} is {order['status']}; only delivered orders can be refunded"}
        if reason == "late":
            lm = order["late_minutes"] or 0
            if lm >= 60:
                percent = 50
            elif lm >= 30:
                percent = 25
            else:
                percent = 0
        elif reason == "quality":
            percent = 50
        elif reason == "wrong_item":
            percent = 100
        else:
            percent = 0
        refund = (order["amount"] * percent + 50) // 100
        return {
            "order_id": order["order_id"],
            "reason": reason,
            "percent": percent,
            "refund": refund,
            "needs_approval": refund > 300,
        }

    def issue_refund(self, order_id, amount):
        oid = str(order_id).strip().upper()
        if oid not in self.orders:
            return {"error": f"order {oid} not found"}
        if any(r["order_id"] == oid for r in self.refunds):
            return {"error": f"order {oid} already refunded"}
        rec = {"order_id": oid, "amount": amount, "refund_id": "RF-" + oid}
        self.refunds.append(rec)
        return dict(rec)

    def escalate_to_human(self, order_id, summary):
        oid = str(order_id).strip().upper()
        ticket = f"ESC-{len(self.escalations) + 1:03d}"
        rec = {"ticket": ticket, "order_id": oid, "summary": summary}
        self.escalations.append(rec)
        return {"ticket": ticket, "message": "A supervisor will call you within 2 hours."}

    # AI-assisted (Gemini), checked by me
    def call(self, name, arguments):
        if name not in _TOOL_SCHEMAS:
            return {"error": f"unknown tool: {name}"}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except Exception:
                return {"error": "arguments are not valid JSON"}
        if not isinstance(arguments, dict):
            return {"error": "arguments are not valid JSON"}
        schema = _TOOL_SCHEMAS[name]
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in arguments:
                return {"error": f"missing argument: {req}"}
        for arg, val in arguments.items():
            if arg not in props:
                return {"error": f"unexpected argument: {arg}"}
            expected_type = props[arg]["type"]
            if expected_type == "string":
                if not isinstance(val, str):
                    return {"error": f"argument {arg} must be string"}
            elif expected_type == "integer":
                if isinstance(val, bool) or not isinstance(val, int):
                    return {"error": f"argument {arg} must be integer"}
            if "enum" in props[arg] and val not in props[arg]["enum"]:
                opts = ", ".join(props[arg]["enum"])
                return {"error": f"{arg} must be one of: {opts}"}
        try:
            return getattr(self, name)(**arguments)
        except Exception as exc:
            return {"error": f"tool failed: {type(exc).__name__}"}
