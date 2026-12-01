"""Rebuildable lookup of VoiceBank sample IDs, splits and byte ranges in the fixed JSONL."""

from automl.dataset.lookup import open_index
from automl.paths import work_directory

from .catalog import index_digest, manifest_rows

_SCHEMA = (
    "CREATE TABLE metadata (version TEXT NOT NULL)",
    "CREATE TABLE samples (ordinal INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, split TEXT NOT NULL, "
    "offset INTEGER NOT NULL, length INTEGER NOT NULL)",
    "CREATE INDEX by_split ON samples (split, ordinal)",
)


def index_path(store, version):
    work = work_directory(store, fallback=store.parent / "work" / store.name)
    return work / "asr_guided_se/versions" / (version + ".sqlite3")


def open_pair_index(index, manifest, version, digest):
    def matches(db):
        rows = db.execute("SELECT ordinal,id,split,offset,length FROM samples ORDER BY ordinal")
        return db.execute("SELECT version FROM metadata").fetchall() == [(version,)] and index_digest(rows) == digest

    def populate(db):
        db.execute("INSERT INTO metadata VALUES (?)", (version,))
        db.executemany("INSERT INTO samples VALUES (?,?,?,?,?)",
                       (key for key, _ in manifest_rows(manifest, version)))

    return open_index(index, _SCHEMA, matches, populate)
