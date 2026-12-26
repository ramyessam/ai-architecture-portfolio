"""RAG Service (online path). One function, `answer`, walks the same hops as the C3 diagram and
records a per-hop latency trace so the P95 budget can be checked against real numbers."""
import json
import re
import time
import uuid
from . import audit, chat_db, config, embedding, prompts, safeguards, tool_gateway, vector_store
from .llm_gateway import Gateway, ProviderError
from .text import est_tokens, tokens

GATEWAY = Gateway()
FOLLOW_UP = re.compile(r"^\s*(and|what about|how about|also|then|و|ماذا عن)\b", re.I)
SPLIT = re.compile(r"\?\s+|\s+and also\s+|\s+and (?=(?:how|what|when|where|can|do|does|is|are)\b)", re.I)


def load_user(user_id):
    users = json.loads((config.DATA / "users.json").read_text(encoding="utf-8"))
    if user_id not in users:
        raise KeyError(f"unknown user {user_id}")
    return dict(users[user_id], id=user_id)


class Trace:
    def __init__(self):
        self.hops, self._t = [], time.perf_counter()

    def hop(self, name):
        now = time.perf_counter()
        self.hops.append((name, round((now - self._t) * 1000, 2)))
        self._t = now


def _rewrite(question, summary, turns, llm_calls):
    """Standalone query + decomposition into at most 3 sub-queries. Never embeds raw transcripts."""
    parts = [p.strip(" ?") for p in SPLIT.split(question) if p and p.strip(" ?")][: config.MAX_SUBQUERIES]
    needs_history = bool(turns) and (FOLLOW_UP.match(question) or len(tokens(question)) <= 3)
    if needs_history:
        prev = turns[-1][1]
        parts = [f"{prev.rstrip(' ?.')} {p}" for p in parts]
    if not (needs_history or len(parts) > 1):
        return [question], False                                  # clear single question: skip the LLM call
    out = GATEWAY.complete("rewrite", prompts.rewrite(question, summary, turns), {"fallback": parts}, max_tokens=120)
    llm_calls.append(out)
    lines = [l.strip(" -•\t") for l in out["text"].splitlines() if l.strip()][: config.MAX_SUBQUERIES]
    return (lines or parts), True


def _retrieve(sub_queries, user):
    col = vector_store.load_current()
    if col["model"] != config.EMBED_MODEL:
        raise vector_store.VectorDBDown("collection was built with a different embedding model version")
    per_query, floor_hits = [], 0
    for q in sub_queries:
        qv = embedding.embed(q, col["idf"])["vector"]
        cands = vector_store.search(col, qv, user["role"], config.TOP_K)
        ranked = [(s, c) for s, c in embedding.rerank(q, cands, col["idf"])["results"] if s >= config.RERANK_FLOOR]
        floor_hits += bool(ranked)
        per_query.append(ranked)
    merged, seen = [], set()
    for ranked in per_query:                                      # at least one chunk per sub-query
        if ranked and ranked[0][1]["chunk_id"] not in seen:
            merged.append(ranked[0]); seen.add(ranked[0][1]["chunk_id"])
    rest = sorted((x for r in per_query for x in r[1:]), key=lambda x: -x[0])
    for s, c in rest:
        if c["chunk_id"] not in seen and len(merged) < config.TOP_N:
            merged.append((s, c)); seen.add(c["chunk_id"])
    return [dict(c, rerank_score=s) for s, c in merged[: config.TOP_N]]


def _outage_fallback(question):
    faq = json.loads((config.DATA / "faq_fallback.json").read_text(encoding="utf-8"))
    q = question.lower()
    for item in faq:
        if any(k in q for k in item["keywords"]):
            return item["answer"]
    return "Policy search is temporarily unavailable. Please check the intranet policy library or contact HR/Ops."


def _compact_if_needed(db, conversation_id, llm_calls):
    """Hybrid: sliding window + compaction. Runs after the reply, so the user never waits on it."""
    summary, turns = chat_db.history(db, conversation_id)
    hist_tokens = sum(est_tokens(u + a) for _, u, a in turns)
    if len(turns) < config.HISTORY_MAX_TURNS and hist_tokens < config.HISTORY_MAX_TOKENS:
        return False
    old = turns[: -config.HISTORY_KEEP]
    if not old:
        return False
    payload = {"old_summary": summary, "turns": old, "max_tokens": config.SUMMARY_MAX_TOKENS}
    out = GATEWAY.complete("summarize", prompts.summarize(summary, old, config.SUMMARY_MAX_TOKENS), payload, max_tokens=config.SUMMARY_MAX_TOKENS)
    llm_calls.append(out)
    chat_db.compact(db, conversation_id, out["text"], old[-1][0])
    return True


def answer(user_id, message, conversation_id=None):
    tr, llm_calls = Trace(), []
    user = load_user(user_id)                                     # Backend Service: SSO identity -> RBAC
    db = chat_db.connect()
    conversation_id = conversation_id or "conv-" + uuid.uuid4().hex[:8]
    chat_db.ensure(db, conversation_id, user_id)
    res = {"conversation_id": conversation_id, "route": None, "answer": "", "citations": [], "sources": [],
           "tool_results": [], "sub_queries": [], "provider": None, "checks": {}, "compacted": False}
    tr.hop("Backend Service")

    def finish(route, text, store=True):
        res.update(route=route, answer=text, llm_calls=len(llm_calls),
                   tokens_in=sum(c["tokens_in"] for c in llm_calls), tokens_out=sum(c["tokens_out"] for c in llm_calls),
                   trace=tr.hops, total_ms=round(sum(ms for _, ms in tr.hops), 2))
        if store:
            chat_db.append_turn(db, conversation_id, res.get("masked_message", ""), text, res["citations"])
            try:
                res["compacted"] = _compact_if_needed(db, conversation_id, llm_calls)
            except ProviderError:
                pass                                              # compaction can wait for the next turn
        audit.log("response", user=user_id, conversation_id=conversation_id, route=route, provider=res["provider"],
                  citations=res["citations"], llm_calls=len(llm_calls), total_ms=res["total_ms"])
        db.close()
        return res

    route = safeguards.intent_gate(message)
    tr.hop("Query Parsing & Intent Gate")
    ok, masked, pii = safeguards.input_safeguard(message)
    res["masked_message"], res["checks"]["input_pii_masked"] = masked, pii
    tr.hop("Input Safeguard")
    if not ok:
        audit.log("safeguard_block", user=user_id, direction="input", reason="prompt injection pattern", prompt=masked)
        return finish("blocked", safeguards.CANNED["blocked"])
    audit.log("prompt", user=user_id, conversation_id=conversation_id, route=route, prompt=masked)
    if route in ("small_talk", "off_topic", "forbidden"):
        return finish(route, safeguards.CANNED[route])

    summary, turns = chat_db.history(db, conversation_id)
    tr.hop("Chatbot DB (read history)")
    if len(tokens(masked)) < 2 and not turns:
        return finish("clarify", safeguards.CANNED["clarify"])
    try:
        sub_queries, used_llm = _rewrite(masked, summary, turns, llm_calls)
    except ProviderError:
        sub_queries = [masked]
    res["sub_queries"] = sub_queries
    tr.hop("Query Rewriting")

    policy_qs, outage = [], False
    for sq in sub_queries:
        proposal = safeguards.propose_tool_call(sq)
        if proposal:
            r = tool_gateway.call(user, proposal[0], proposal[1], db, conversation_id, calls_so_far=len(res["tool_results"]))
            res["tool_results"].append(r)
        else:
            policy_qs.append(sq)
    if res["tool_results"]:
        tr.hop("Tool Gateway")

    sources = []
    if policy_qs:
        try:
            sources = _retrieve(policy_qs, user)
        except vector_store.VectorDBDown as e:
            outage = True
            audit.log("vector_db_circuit_open", reason=str(e))
        tr.hop("Query Embedding + Retrieval & Rerank")
    res["sources"] = [{"chunk_id": s["chunk_id"], "section_path": s["section_path"], "score": s["rerank_score"]} for s in sources]

    ok_tools = [t for t in res["tool_results"] if t["status"] == "OK"]
    other_tools = [t for t in res["tool_results"] if t["status"] != "OK"]
    notes = []
    for t in other_tools:
        if t["status"] == "DENIED":
            notes.append(f"I can't run {t['tool']} for you: {t['reason']}.")
        elif t["status"] == "PENDING_APPROVAL":
            notes.append(f"{t['tool']} changes data, so I did not run it. Request {t['action_id']} is waiting for human approval.")
        else:
            notes.append(f"{t['tool']}: {t['result']}.")

    if outage and not ok_tools:                                   # token-free Rule-Based Outage Fallback
        return finish("outage_fallback", " ".join(notes + [_outage_fallback(masked)]))
    if not sources and not ok_tools:
        return finish("tool_lookup" if other_tools else "dont_know",
                      " ".join(notes) if notes else safeguards.CANNED["dont_know"])
    if ok_tools and not sources and not policy_qs:                # pattern lookup: no LLM needed
        res["citations"] = [f"T{i}" for i in range(1, len(ok_tools) + 1)]
        text = " ".join(f"{t['tool']}: {t['result']} [T{i}]" for i, t in enumerate(ok_tools, 1))
        return finish("tool_lookup", " ".join(notes + [text]))

    payload = {"question": masked, "sources": sources, "tool_results": ok_tools}
    try:
        out = GATEWAY.complete("generate", prompts.generate(masked, summary, turns[-config.HISTORY_MAX_TURNS:], sources, ok_tools), payload)
    except ProviderError as e:
        audit.log("llm_all_down", error=str(e))
        return finish("outage_fallback", " ".join(notes + [_outage_fallback(masked)]))
    llm_calls.append(out)
    res["provider"], res["failover"] = f"{out['provider']} ({out['model']})", out["failover"]
    tr.hop("LLM Generation (via LLM Gateway)")

    ok, text, checks = safeguards.output_safeguard(out["text"], sources, ok_tools)
    res["checks"].update(checks)
    tr.hop("Output Safeguard")
    if not ok:
        audit.log("safeguard_block", user=user_id, direction="output", checks=checks)
        return finish("dont_know", safeguards.CANNED["dont_know"])
    if checks["refusal"]:
        return finish("dont_know", safeguards.CANNED["dont_know"])
    res["citations"] = ([sources[int(n) - 1]["chunk_id"] for n in dict.fromkeys(re.findall(r"\[S(\d+)\]", text))]
                        + [f"T{n}" for n in dict.fromkeys(re.findall(r"\[T(\d+)\]", text))])
    if outage:
        notes.append(_outage_fallback(masked))
    return finish("policy_q" if not ok_tools else "policy_q+tool", " ".join(notes + [text]))
