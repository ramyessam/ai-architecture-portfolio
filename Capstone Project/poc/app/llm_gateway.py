"""LLM Gateway (Provider Adapters): one internal API, health checks, circuit breaker, failover.

The RAG Service calls `complete(task, prompt, payload)` and never imports a provider SDK.
Adding a provider = one new adapter class. PoC adapters: Gemini (free tier) and a deterministic
mock that plays the warm standby and lets the slice run offline.
"""
import json
import re
import time
import urllib.request
from . import audit, config
from .text import est_tokens, tokens


class ProviderError(Exception):
    pass


class GeminiAdapter:
    name = "gemini"
    MODELS = {"generate": ("GEN_MODEL", "gemini-3.8-flash"), "rewrite": ("REWRITE_MODEL", "gemini-3.5-flash-lite"),
              "summarize": ("REWRITE_MODEL", "gemini-3.5-flash-lite"), "judge": ("JUDGE_MODEL", "gemma-4-31b-it")}

    def configured(self):
        return bool(config.env("GEMINI_API_KEY")) and not config.flag("SIMULATE_PRIMARY_LLM_DOWN")

    def complete(self, task, prompt, payload, max_tokens):
        if not self.configured():
            raise ProviderError("primary unavailable (no key, or simulated outage)")
        model = config.env(*self.MODELS[task])
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens}}
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": config.env("GEMINI_API_KEY")})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
            usage = data.get("usageMetadata", {})
        except Exception as e:                                   # timeout, 429, 5xx, malformed body
            raise ProviderError(f"{type(e).__name__}: {e}") from e
        return {"text": text, "model": model, "tokens_in": usage.get("promptTokenCount", est_tokens(prompt)),
                "tokens_out": usage.get("candidatesTokenCount", est_tokens(text))}


class MockAdapter:
    """Deterministic stand-in for the Private Cloud LLM Cluster. It works from the structured
    payload, so its answers are extractive and repeatable (useful for CI evals)."""
    name = "mock-standby"

    def configured(self):
        return True

    def complete(self, task, prompt, payload, max_tokens):
        text = getattr(self, f"_{task}")(payload)
        return {"text": text, "model": "mock-extractive@1", "tokens_in": est_tokens(prompt), "tokens_out": est_tokens(text)}

    def _generate(self, p):
        q = set(tokens(p["question"]))
        scored = []
        for i, s in enumerate(p["sources"], 1):
            for j, sent in enumerate(re.split(r"(?<=[.!?؟])\s+", s["text"])):
                overlap = len(q & set(tokens(sent)))
                if overlap:
                    scored.append((-overlap, i, j, sent.strip()))
        scored.sort()
        best = -scored[0][0] if scored else 0
        lines = [f"{sent} [S{i}]" for o, i, j, sent in scored[:2] if -o >= 0.6 * best]
        lines += [f"{t['tool']}: {t['result']} [T{i}]" for i, t in enumerate(p["tool_results"], 1)]
        return " ".join(lines) if lines else "I don't know."

    def _rewrite(self, p):
        return "\n".join(p["fallback"])

    def _summarize(self, p):
        words = " ".join(f"User asked: {u} Assistant answered: {a}" for _, u, a in p["turns"]).split()
        return ((p["old_summary"] + " ") if p["old_summary"] else "") + " ".join(words[: p["max_tokens"]])

    def _judge(self, p):
        return json.dumps(p["proxy"])


class Gateway:
    def __init__(self):
        self.adapters = [GeminiAdapter(), MockAdapter()]            # priority order: primary, standby
        self.state = {a.name: {"failures": 0, "opened_at": 0.0} for a in self.adapters}

    def health(self):
        """What the 10 s probe reads. open = circuit open, traffic goes to the next adapter."""
        now = time.time()
        return {a.name: ("unconfigured" if not a.configured() else
                         "open" if now - self.state[a.name]["opened_at"] < config.CIRCUIT_COOLDOWN_S else "healthy")
                for a in self.adapters}

    def complete(self, task, prompt, payload, max_tokens=800):
        errors = []
        for a in self.adapters:
            st = self.state[a.name]
            if not a.configured() or time.time() - st["opened_at"] < config.CIRCUIT_COOLDOWN_S:
                errors.append(f"{a.name}: skipped")
                continue
            try:
                t0 = time.perf_counter()
                out = a.complete(task, prompt, payload, max_tokens)
                st["failures"] = 0
                out.update(provider=a.name, latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                           failover=bool(errors and a is not self.adapters[0]))
                if out["failover"]:
                    audit.log("llm_failover", task=task, to=a.name, skipped=errors)
                return out
            except ProviderError as e:
                st["failures"] += 1
                errors.append(f"{a.name}: {e}")
                if st["failures"] >= config.CIRCUIT_FAILURES:
                    st["opened_at"] = time.time()
                    audit.log("llm_circuit_open", provider=a.name)
        raise ProviderError("all providers down: " + "; ".join(errors))
