"""Local workflow persistence. A transaction commits each result at most once."""
import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, configuration TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    run_id TEXT NOT NULL REFERENCES runs(run_id), item_id TEXT NOT NULL,
    input_digest TEXT NOT NULL, result TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
CREATE TABLE IF NOT EXISTS feedback (
    run_id TEXT NOT NULL, item_id TEXT NOT NULL, event_id TEXT NOT NULL,
    category TEXT NOT NULL, PRIMARY KEY (run_id, event_id),
    FOREIGN KEY (run_id, item_id) REFERENCES results(run_id, item_id)
);
"""
FEEDBACK = {"helpful", "unclear", "missed_limitation", "unnecessary_review", "wrong_citation"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@contextmanager
def database(path):
    conn = sqlite3.connect(path, timeout=15)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        yield conn
    finally:
        conn.close()


def configure(conn, run_id, config):
    with conn:
        conn.execute("INSERT OR IGNORE INTO runs VALUES (?, ?)", (run_id, canonical(config)))
        current, = conn.execute("SELECT configuration FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if current != canonical(config):
            raise ValueError("run configuration changed; choose a new run ID")


def persist(conn, run_id, item_id, payload, evaluate):
    """Commit once, reuse completed work on replay, and reject changed inputs."""
    fingerprint = digest(payload)

    def cached():
        row = conn.execute("SELECT input_digest, result FROM results WHERE run_id=? AND item_id=?",
                           (run_id, item_id)).fetchone()
        if row is None:
            return None
        if row[0] != fingerprint:
            raise ValueError("item changed under existing run ID")
        return json.loads(row[1])

    existing = cached()
    if existing is not None:
        return existing
    result = evaluate(payload)
    with conn:
        conn.execute("INSERT OR IGNORE INTO results VALUES (?, ?, ?, ?)",
                     (run_id, item_id, fingerprint, canonical(result)))
        return cached()


def record_feedback(conn, run_id, item_id, event_id, category):
    if category not in FEEDBACK or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", event_id):
        raise ValueError("invalid feedback event")
    with conn:
        conn.execute("INSERT OR IGNORE INTO feedback VALUES (?, ?, ?, ?)",
                     (run_id, item_id, event_id, category))
        row = conn.execute("SELECT item_id, category FROM feedback WHERE run_id=? AND event_id=?",
                           (run_id, event_id)).fetchone()
        if row != (item_id, category):
            raise ValueError("feedback ID already used with different content")
