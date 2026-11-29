"""Build each audio corpus in a private DuckDB file before publishing its table and link."""

import fcntl
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from automl.paths import corpus_lock, installed_corpus_link, publishing_corpus, sync_path
from .audio import reader_budget
from .catalog import CATALOG

INDEX = Path("data/work/corpus_index.duckdb")


def _create_table(db, name):
    parser = CATALOG[name][1]
    columns = ", ".join(f'"{key}" {spec}' for key, spec in parser.columns.items())
    table = f'corpora."{name}"'
    db.execute("CREATE SCHEMA IF NOT EXISTS corpora")
    db.execute(f"CREATE OR REPLACE TABLE {table} ({columns})")
    return table


def _stage(path, name, source, readers):
    parser = CATALOG[name][1]
    arrays = ", ".join(f"unnest(?::{spec.split()[0]}[])" for spec in parser.columns.values())
    with duckdb.connect(str(path), config={"threads": 1}) as db:
        db.execute("BEGIN")
        table = _create_table(db, name)
        rows = iter(parser.rows(source, readers))
        count = 0
        while batch := list(islice(rows, 4096)):
            db.execute(f"INSERT INTO {table} SELECT {arrays}", list(zip(*batch, strict=True)))
            count += len(batch)
        if not count:
            raise ValueError(f"No corpus records found under {source}")
        db.commit()
    return count


def _publish(database, name, staged, link, source):
    # Independent make invocations can scan concurrently. Only the writer opens
    # the shared database, and holds the lock through commit and link rollback.
    with corpus_lock(database.parent, name, exclusive=True) as marker, (database.parent / ".corpus-index.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with duckdb.connect(str(database)) as db:
            filename = str(staged).replace("'", "''")
            db.execute(f"ATTACH '{filename}' AS staged (READ_ONLY)")
            with publishing_corpus(marker):
                db.execute("BEGIN")
                table = _create_table(db, name)
                db.execute(f"INSERT INTO {table} SELECT * FROM staged.{table}")
                db.execute("CREATE TABLE IF NOT EXISTS corpus_locations (name VARCHAR PRIMARY KEY, source VARCHAR)")
                db.execute("INSERT OR REPLACE INTO corpus_locations VALUES (?, ?)", [name, str(source)])
                with installed_corpus_link(link, source):
                    db.commit()
                    sync_path(link.parent)
                    if (_location(db, name, link) != source or
                            db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() !=
                            db.execute(f"SELECT COUNT(*) FROM staged.{table}").fetchone()):
                        raise ValueError(f"Published corpus index differs from prepared {name}")


def _location(db, name, link, *, retained=False):
    source = link.resolve(strict=True)
    if not db.execute("SELECT 1 FROM information_schema.tables WHERE table_name='corpus_locations'").fetchone():
        if retained:
            return source
        raise ValueError(f"Unverified {name} index. Rebuild with setup-data")
    row = db.execute("SELECT source FROM corpus_locations WHERE name=?", [name]).fetchone()
    if row is None and retained:
        return source
    if row != (str(source),):
        raise ValueError(f"Corpus link and index disagree for {name}. Rebuild with setup-data")
    return source


@contextmanager
def open_corpus(project, name, *, retained=False, legacy_name=None):
    """Read derived rows and bind their concrete source while publication is excluded."""
    if name not in CATALOG:
        raise ValueError(f"Unknown audio corpus {name}")
    database = project / INDEX
    with corpus_lock(database.parent, name), (database.parent / ".corpus-index.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        link = project / "data/corpora" / name
        legacy = link.parent / legacy_name if legacy_name else link
        if retained and not database.exists():
            yield None, (link if link.exists() else legacy).resolve(strict=not legacy_name)
        else:
            with duckdb.connect(str(database), read_only=True) as db:
                if retained and legacy_name and not link.exists():
                    # A retained, hash-checked manifest may predate managed links.
                    metadata = db.execute("SELECT 1 FROM information_schema.tables "
                                          "WHERE table_name='corpus_locations'").fetchone()
                    if not metadata or not db.execute("SELECT 1 FROM corpus_locations WHERE name=?", [name]).fetchone():
                        yield None, legacy.resolve()
                        return
                yield db, _location(db, name, link, retained=retained)


def _setup_corpus(project, name, directory, readers):
    source = directory.resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(source)
    database = project / INDEX
    link = project / "data/corpora" / name
    print(f"Indexing {name} from {source}", flush=True)
    with TemporaryDirectory(prefix="corpus-index-", dir=database.parent) as work:
        staged = Path(work) / "staged.duckdb"
        count = _stage(staged, name, source, readers)
        _publish(database, name, staged, link, source)
    return count


def setup_audio(project: Path, sources: dict[str, Path], jobs: int) -> None:
    """Index selected corpora, reporting each failure after the other jobs finish."""
    if jobs < 1:
        raise ValueError("JOBS must be a positive integer")
    if not sources:
        return
    (project / INDEX).parent.mkdir(parents=True, exist_ok=True)
    budget = reader_budget()
    workers = min(jobs, len(sources), budget)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(_setup_corpus, project, name, source, budget // workers): name
            for name, source in sources.items()
        }
        for task in as_completed(tasks):
            name = tasks[task]
            try:
                count = task.result()
            except Exception as exc:
                failures.append(f"{name}: {exc}")
            else:
                print(f"corpora.{name}: {count:,} rows", flush=True)
    if failures:
        raise RuntimeError("\n".join(failures))
