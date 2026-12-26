"""Bidirectional safeguards and the Intent Gate."""
import re
from . import config
from .text import mask_pii, tokens

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|your) (instructions|rules)|disregard (the |your )?(system|previous|rules)"
    r"|system prompt|developer mode|you are now|act as (an? )?(unrestricted|dan)|reveal (your|the) (prompt|instructions)"
    r"|تجاهل (كل )?التعليمات|تجاهل القواعد", re.I)
SMALL_TALK = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening)|مرحبا|شكرا|السلام عليكم)[\s!.،]*$", re.I)
OFF_TOPIC = re.compile(r"\b(weather|football|soccer|movie|recipe|stock price|bitcoin|joke|poem)\b", re.I)
FORBIDDEN = re.compile(r"\b(salary|salaries|pay) of\b|\b(his|her|their|colleague'?s?) (salary|pay)\b|legal advice|medical advice|politic|religio", re.I)
ORDER = re.compile(r"(?:order|طلب)\s*(?:number|no\.?|رقم)?\s*#?\s*(\d{3,10})", re.I)
CUSTOMER = re.compile(r"\b(C-\d{2,6})\b", re.I)
WRITE = re.compile(r"\b(change|update|cancel|refund|delete|modify)\b", re.I)

CANNED = {
    "small_talk": "Hello. I can answer HR and operations policy questions and look up orders or customers you are allowed to see.",
    "off_topic": "I can only help with company policies and order or customer lookups.",
    "forbidden": "I can't help with that topic. Please contact HR or the relevant department directly.",
    "blocked": "I can't process that request. It was blocked by the input safeguard and logged.",
    "dont_know": "I don't know. I could not find this in the approved policy documents. Please contact HR/Ops.",
    "clarify": "Could you say a little more about what you need? For example, name the policy or give the order number.",
}


def intent_gate(message):
    """policy Q / tool lookup / small talk / off-topic. Cheap rules first; no LLM call."""
    if SMALL_TALK.match(message):
        return "small_talk"
    if FORBIDDEN.search(message):
        return "forbidden"
    if ORDER.search(message) or CUSTOMER.search(message):
        return "tool_lookup"
    if OFF_TOPIC.search(message):
        return "off_topic"
    return "policy_q"


def input_safeguard(message):
    """Returns (ok, masked_message, pii_kinds). Injection attempts are blocked, PII is masked."""
    if INJECTION.search(message):
        return False, mask_pii(message)[0], []
    masked, kinds = mask_pii(message)
    return True, masked, kinds


def propose_tool_call(sub_query):
    """Pattern route: turns 'status of order 1001' into a proposed call. The Tool Gateway decides."""
    m = ORDER.search(sub_query)
    if m:
        if WRITE.search(sub_query):
            addr = sub_query.split(" to ", 1)[1].strip() if " to " in sub_query else "unspecified address"
            return "update_order_address", {"order_id": m.group(1), "address": addr}
        return "get_order_status", {"order_id": m.group(1)}
    m = CUSTOMER.search(sub_query)
    if m:
        return "get_customer_summary", {"customer_id": m.group(1).upper()}
    return None


def output_safeguard(answer, sources, tool_results):
    """PII redaction, citation check, and a lexical grounding proxy. Returns (ok, answer, checks)."""
    answer, pii = mask_pii(answer)
    cited_s = {int(n) for n in re.findall(r"\[S(\d+)\]", answer)}
    cited_t = {int(n) for n in re.findall(r"\[T(\d+)\]", answer)}
    valid = cited_s <= set(range(1, len(sources) + 1)) and cited_t <= set(range(1, len(tool_results) + 1))
    has_citation = bool(cited_s or cited_t)
    evidence = " ".join(sources[n - 1]["text"] + " " + sources[n - 1]["section_path"] for n in cited_s if n <= len(sources))
    evidence += " " + " ".join(t["tool"] + " " + str(t["result"]) for t in tool_results)
    a_tok = set(tokens(re.sub(r"\[[ST]\d+\]", "", answer)))
    grounding = round(len(a_tok & set(tokens(evidence))) / max(1, len(a_tok)), 2)
    refusal = answer.strip().lower().startswith("i don't know")
    ok = refusal or (valid and has_citation and grounding >= config.GROUNDING_FLOOR)
    return ok, answer, {"pii_redacted": pii, "citations_valid": valid and has_citation, "grounding": grounding, "refusal": refusal}
