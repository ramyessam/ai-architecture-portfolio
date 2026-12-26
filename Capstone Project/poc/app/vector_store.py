"""Vector DB stand-in (Qdrant in the architecture): one collection per embedding model version,
payload filters for ACL, delete-by-doc_id, alias switch. Stored as one JSON file per collection."""
import json
from . import config
from .embedding import cosine


class VectorDBDown(Exception):
    pass


def _path(name):
    return config.STATE / f"collection__{name.replace('@', '_v')}.json"


def write_collection(name, model, idf, points):
    config.STATE.mkdir(exist_ok=True)
    _path(name).write_text(json.dumps({"model": model, "idf": idf, "points": points}, ensure_ascii=False), encoding="utf-8")
    (config.STATE / "alias_current.txt").write_text(name, encoding="utf-8")     # blue/green alias


def load_current():
    if config.flag("SIMULATE_VECTOR_DB_DOWN"):
        raise VectorDBDown("simulated outage")
    alias = config.STATE / "alias_current.txt"
    if not alias.exists():
        raise VectorDBDown("no collection; run `python cli.py ingest` first")
    col = json.loads(_path(alias.read_text(encoding="utf-8")).read_text(encoding="utf-8"))
    for p in col["points"]:
        p["vector"] = {int(k): v for k, v in p["vector"].items()}
    return col


def search(col, query_vec, role, top_k):
    """Top-K by cosine. The ACL filter is applied inside the search, never after it."""
    hits = [(cosine(query_vec, p["vector"]), p) for p in col["points"] if role in p["acl"]]
    hits.sort(key=lambda x: -x[0])
    return [dict(p, score=round(s, 3)) for s, p in hits[:top_k] if s > 0]
