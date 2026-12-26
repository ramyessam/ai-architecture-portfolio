# PoC: Internal Operations Assistant (RAG + read-only tools)

A small vertical slice of the architecture. It walks both paths of the C3 diagram with every control in place, using synthetic policies and a mocked CRM.

## Run

```bash
python cli.py demo                         # 15 scripted scenarios
python cli.py ask --user u_cs "What is the status of order 1001?"
python cli.py chat --user u_emp            # multi-turn
python evals/run_evals.py                  # golden set, drills, release gate
python evals/run_evals.py --update         # accept this run as the new baseline
```

Python 3.10+, standard library only.

### With the Gemini free tier

```bash
cp .env.example .env        # then set GEMINI_API_KEY
python cli.py health        # gemini: healthy, mock-standby: healthy
```

Gemini becomes the primary provider and the mock stays as the standby. Model names are settings (`GEN_MODEL`, `REWRITE_MODEL`, `JUDGE_MODEL`); check them against the current free-tier list in Google AI Studio, because it changes. The judge defaults to a Gemma model so that it is not the generator grading itself. The free tier allows only a few requests a minute, so run the evals once and avoid loops.

**This path was written against the documented REST API but has not been executed.** Run `python cli.py ask "How many days of annual leave do I get?"` once with your key before recording. If the call fails, the gateway fails over to the mock and the output shows `provider: mock-standby`.

Gemini is hosted outside the Kingdom: use the synthetic data in `data/` only.

### Failure drills

```bash
SIMULATE_VECTOR_DB_DOWN=1   python cli.py ask "How many days of sick leave do I get?"
SIMULATE_PRIMARY_LLM_DOWN=1 python cli.py ask "What is the domestic per diem?"
```

## Users

| User | Role | Region | Can do |
|---|---|---|---|
| `u_emp` | employee | riyadh | Policy questions |
| `u_cs` | customer_service | riyadh | Policy questions; lookups for Riyadh records |
| `u_hr` | hr | riyadh | Policy questions, including HR-only documents |
| `u_admin` | ops_admin | all | Everything read-only |

## Map from architecture component to code

| Component (C2 / C3 name) | File |
|---|---|
| Ingestion Service, PII Hash-on-Write, Index Writer | `app/ingestion.py` |
| Embedding Service (`/embed`, `/rerank`) | `app/embedding.py` |
| Vector DB (collection per model version, ACL filter) | `app/vector_store.py` |
| Query Parsing & Intent Gate, Input Safeguard, Output Safeguard | `app/safeguards.py` |
| Query Rewriting, Retrieval & Rerank, LLM Generation, Rule-Based Outage Fallback | `app/rag_service.py` |
| LLM Gateway (Provider Adapters) | `app/llm_gateway.py` |
| Tool Gateway, tool contracts, approval hook | `app/tool_gateway.py` |
| Chatbot DB, `pending_actions` | `app/chat_db.py` |
| Audit Log | `app/audit.py` |
| Prompts (kept out of the adapters) | `app/prompts.py` |

## What is real and what is a stand-in

| Real | Stand-in |
|---|---|
| Control flow, RBAC, row-level scope, ACL filtering | Embedding: hashed TF-IDF instead of a neural model |
| PII masking and keyed hashing, injection checks | Reranker: lexical overlap instead of a cross-encoder |
| Hybrid compaction, query rewriting and decomposition | Vector DB: a JSON file instead of Qdrant |
| Circuit breaker and failover, token-free fallback | Chatbot DB: SQLite instead of Postgres |
| Golden set, per-stage metrics, baseline and release gate | Standby LLM: a deterministic extractive mock |

In the architecture the model proposes tool calls. In this slice the proposal comes from pattern matching on the sub-query; the Tool Gateway enforces the same checks either way. Responses are printed whole, not streamed.

## Last eval run

See `evals/results/latest.json` and `sample_output/`. On the mock: 10 of 10 golden cases and 4 of 4 drills pass, and the gate is `PASS`. With the ACL filter removed as a test, the gate blocks the release.
