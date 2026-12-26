"""Chatbot DB (relational SQL): turns keyed by conversation_id, a rolling summary, and the
pending_actions table that Round 2's human approval step will use. Only masked text is stored."""
import sqlite3
import time
from . import config


def connect():
    config.STATE.mkdir(exist_ok=True)
    db = sqlite3.connect(config.STATE / "chatbot.db")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS conversations(conversation_id TEXT PRIMARY KEY, user_id TEXT, summary TEXT DEFAULT '', created REAL);
    CREATE TABLE IF NOT EXISTS messages(conversation_id TEXT, turn_no INTEGER, role TEXT, masked_text TEXT, citations TEXT,
                                        compacted INTEGER DEFAULT 0, PRIMARY KEY(conversation_id, turn_no, role));
    CREATE TABLE IF NOT EXISTS pending_actions(action_id TEXT PRIMARY KEY, conversation_id TEXT, user_id TEXT, tool TEXT, args TEXT,
                                               status TEXT, idempotency_key TEXT UNIQUE, created REAL, expires REAL, decided_by TEXT);
    """)
    return db


def ensure(db, conversation_id, user_id):
    db.execute("INSERT OR IGNORE INTO conversations VALUES(?,?,?,?)", (conversation_id, user_id, "", time.time()))
    db.commit()


def history(db, conversation_id):
    """Returns (summary, [(turn_no, user_text, assistant_text)]) for turns not yet compacted."""
    summary = db.execute("SELECT summary FROM conversations WHERE conversation_id=?", (conversation_id,)).fetchone()
    rows = db.execute("SELECT turn_no, role, masked_text FROM messages WHERE conversation_id=? AND compacted=0 ORDER BY turn_no, role DESC",
                      (conversation_id,)).fetchall()
    turns = {}
    for turn_no, role, text in rows:
        turns.setdefault(turn_no, {})[role] = text
    return (summary[0] if summary else ""), [(n, t.get("user", ""), t.get("assistant", "")) for n, t in sorted(turns.items())]


def append_turn(db, conversation_id, user_text, assistant_text, citations):
    n = db.execute("SELECT COALESCE(MAX(turn_no),0)+1 FROM messages WHERE conversation_id=?", (conversation_id,)).fetchone()[0]
    db.execute("INSERT INTO messages VALUES(?,?,?,?,?,0)", (conversation_id, n, "user", user_text, ""))
    db.execute("INSERT INTO messages VALUES(?,?,?,?,?,0)", (conversation_id, n, "assistant", assistant_text, ",".join(citations)))
    db.commit()
    return n


def compact(db, conversation_id, summary, upto_turn):
    db.execute("UPDATE conversations SET summary=? WHERE conversation_id=?", (summary, conversation_id))
    db.execute("UPDATE messages SET compacted=1 WHERE conversation_id=? AND turn_no<=?", (conversation_id, upto_turn))
    db.commit()
