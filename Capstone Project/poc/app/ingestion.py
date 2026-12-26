"""Ingestion Service (offline path): parse -> PII Hash-on-Write -> heading-aware chunks with
metadata -> /embed batch -> Index Writer (upsert, delete-by doc_id, alias switch)."""
import hashlib
import hmac
import math
import re
from collections import Counter
from . import audit, config, embedding, vector_store
from .text import PII_PATTERNS, tokens

INJECTION_IN_DOC = re.compile(r"ignore (all |any )?(previous|prior|above) instructions|disregard (the )?(system|previous)", re.I)


def hash_on_write(text):
    """Keyed HMAC, not a plain hash: a 10-digit national ID is brute-forceable without a key."""
    key = config.env("PII_HMAC_KEY", "change-me").encode()
    n = 0
    for kind, pat in PII_PATTERNS:
        def repl(m, kind=kind):
            nonlocal n
            n += 1
            return f"[{kind}:{hmac.new(key, m.group().encode(), hashlib.sha256).hexdigest()[:8]}]"
        text = pat.sub(repl, text)
    return text, n


def parse(path):
    raw = path.read_text(encoding="utf-8")
    meta, body = {}, raw
    if raw.startswith("---"):
        head, body = raw[3:].split("---", 1)
        for line in head.strip().splitlines():
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    meta["acl"] = [a.strip() for a in meta.get("acl", "[]").strip("[]").split(",") if a.strip()]
    meta["sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return meta, body


def chunk(meta, body):
    """One chunk per heading section, with the section path prepended for exact citations."""
    chunks, title, section, buf = [], meta.get("title", ""), None, []

    def flush():
        text = " ".join(" ".join(buf).split())
        if section and text:
            chunks.append({"chunk_id": f"{meta['doc_id']}#{len(chunks) + 1}", "doc_id": meta["doc_id"],
                           "version": meta.get("version", "1"), "sha256": meta["sha256"], "acl": meta["acl"],
                           "lang": meta.get("lang", "en"), "title": title, "section_path": f"{title} > {section}", "text": text})
    for line in body.splitlines():
        if line.startswith("## "):
            flush()
            section, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line)
    flush()
    return chunks


def run():
    all_chunks, report = [], {"docs": 0, "chunks": 0, "pii_hashed": 0, "quarantined": []}
    for path in sorted((config.DATA / "policies").glob("*.md")):
        meta, body = parse(path)
        body, n = hash_on_write(body)
        report["pii_hashed"] += n
        report["docs"] += 1
        for c in chunk(meta, body):
            if INJECTION_IN_DOC.search(c["text"]):            # indirect prompt injection: never index it
                report["quarantined"].append(c["chunk_id"])
                audit.log("ingestion_quarantine", chunk_id=c["chunk_id"], reason="instruction-like text")
                continue
            all_chunks.append(c)
    df = Counter(t for c in all_chunks for t in set(tokens(c["section_path"] + " " + c["text"])))
    n_docs = len(all_chunks)
    idf = {t: round(math.log(1 + n_docs / d), 4) for t, d in df.items()}
    idf["__default__"] = round(math.log(1 + n_docs), 4)
    for c in all_chunks:
        c["vector"] = embedding.embed(c["section_path"] + " " + c["text"], idf)["vector"]
    vector_store.write_collection(f"policies__{config.EMBED_MODEL}", config.EMBED_MODEL, idf, all_chunks)
    report["chunks"] = len(all_chunks)
    audit.log("ingestion_done", **{k: v for k, v in report.items()})
    return report
