"""Audit Log -> SIEM. Append-only JSONL; every event is PII-masked before it is written."""
import json
import time
from . import config
from .text import mask_pii


def log(event, **fields):
    config.STATE.mkdir(exist_ok=True)
    rec = {"ts": round(time.time(), 3), "event": event}
    for k, v in fields.items():
        rec[k] = mask_pii(v)[0] if isinstance(v, str) else v
    with open(config.STATE / "audit.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
