"""Tool Gateway: the only way to reach the CRM / Order API.

The model (or the intent gate) only PROPOSES a call. The gateway decides: allow-list, schema
validation, RBAC from the caller's own identity, row-level scope, call budget, PII masking of
the result, and an audit event for every decision. Tools with side effects are never executed
here: they are parked in pending_actions for a human approval step (Round 2 hook).
"""
import hashlib
import json
import re
import time
from . import audit, config
from .text import mask_pii

# Tool contracts. This registry is the extension point for the agentic layer.
CONTRACTS = {
    "get_order_status": {
        "description": "Status and ETA of one order.",
        "args": {"order_id": r"^\d{3,10}$"},
        "roles": ["customer_service", "ops_admin"],
        "scope": "region",                 # row-level: caller.region must match the record
        "side_effects": "none", "requires_approval": False, "timeout_ms": 800,
    },
    "get_customer_summary": {
        "description": "Tier and open orders of one customer. Contact fields come back masked.",
        "args": {"customer_id": r"^C-\d{2,6}$"},
        "roles": ["customer_service", "ops_admin"],
        "scope": "region",
        "side_effects": "none", "requires_approval": False, "timeout_ms": 800,
    },
    "update_order_address": {              # registered to show the approval hook; no executor exists
        "description": "Change the delivery address of an order.",
        "args": {"order_id": r"^\d{3,10}$", "address": r"^.{5,200}$"},
        "roles": ["customer_service", "ops_admin"],
        "scope": "region",
        "side_effects": "write", "requires_approval": True, "timeout_ms": 2000,
    },
}


def _crm():
    return json.loads((config.DATA / "crm.json").read_text(encoding="utf-8"))


def _deny(user, tool, args, reason):
    audit.log("tool_denied", user=user["id"], role=user["role"], tool=tool, args=args, reason=reason)
    return {"tool": tool, "status": "DENIED", "reason": reason}


def call(user, tool, args, db=None, conversation_id=None, calls_so_far=0):
    c = CONTRACTS.get(tool)
    if c is None:
        return _deny(user, tool, args, "tool not on the allow-list")
    if calls_so_far >= config.MAX_TOOL_CALLS:
        return _deny(user, tool, args, "tool call budget exceeded")
    if set(args) != set(c["args"]) or not all(re.match(p, str(args[k])) for k, p in c["args"].items()):
        return _deny(user, tool, args, "arguments failed schema validation")
    if user["role"] not in c["roles"]:
        return _deny(user, tool, args, f"role '{user['role']}' may not call this tool")

    crm = _crm()
    if "order_id" in args:
        record = crm["orders"].get(args["order_id"])
    else:
        record = crm["customers"].get(args["customer_id"])
    if record is None:
        audit.log("tool_call", user=user["id"], tool=tool, args=args, outcome="not_found")
        return {"tool": tool, "status": "NOT_FOUND", "result": "no such record"}
    if c["scope"] == "region" and user["region"] not in ("all", record["region"]):
        return _deny(user, tool, args, "record is outside the caller's region")

    if c["side_effects"] != "none" or c["requires_approval"]:
        key = hashlib.sha256(json.dumps([user["id"], tool, args], sort_keys=True).encode()).hexdigest()[:16]
        action_id = "A-" + key[:6]
        if db is not None:
            db.execute("INSERT OR IGNORE INTO pending_actions VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (action_id, conversation_id, user["id"], tool, json.dumps(args), "PENDING_APPROVAL", key,
                        time.time(), time.time() + 24 * 3600, None))
            db.commit()
        audit.log("tool_pending_approval", user=user["id"], tool=tool, args=args, action_id=action_id)
        return {"tool": tool, "status": "PENDING_APPROVAL", "action_id": action_id,
                "result": "write actions are not executed by the assistant; parked for human approval"}

    if tool == "get_order_status":
        result = {"order_id": args["order_id"], "status": record["status"], "eta": record["eta"], "items": record["items"]}
    else:
        result = {"customer_id": args["customer_id"], "tier": record["tier"], "open_orders": record["open_orders"],
                  "phone": record["phone"], "email": record["email"]}
    masked, _ = mask_pii(json.dumps(result, ensure_ascii=False))       # PII never reaches the prompt or the reply
    audit.log("tool_call", user=user["id"], role=user["role"], tool=tool, args=args, outcome="ok")
    return {"tool": tool, "status": "OK", "result": masked}
