"""Settings. Everything is read from the environment (see .env.example)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATE = ROOT / ".state"          # vector collection, Chatbot DB, audit log (git-ignored)


def _load_dotenv():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def env(name, default=""):
    return os.environ.get(name, default)


def flag(name):
    return env(name, "0").lower() in ("1", "true", "yes")


EMBED_MODEL = "local-hash-tfidf@1"   # pinned model + version, stored on the collection
EMBED_DIM = 1024
TOP_K = 20                           # retrieve
TOP_N = 5                            # after rerank
RERANK_FLOOR = 0.30                  # below this -> "I don't know"
GROUNDING_FLOOR = 0.35               # Output Safeguard lexical grounding proxy
CONTEXT_BUDGET = 8000                # tokens
HISTORY_MAX_TURNS = 10               # compaction trigger (turns)
HISTORY_MAX_TOKENS = 3000            # compaction trigger (tokens)
HISTORY_KEEP = 6                     # verbatim turns kept after compaction
SUMMARY_MAX_TOKENS = 400
MAX_SUBQUERIES = 3
MAX_TOOL_CALLS = 3
CIRCUIT_FAILURES = 3                 # consecutive failures before the circuit opens
CIRCUIT_COOLDOWN_S = 30
