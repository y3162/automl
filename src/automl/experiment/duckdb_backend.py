"""DuckDB connections and transaction execution inside the Store manager."""

import re
from dataclasses import dataclass
from itertools import islice

# Use the native driver so the owner controls when connections are opened.
import _duckdb as duckdb
from _duckdb import StatementType

from .db_result import ROWS_PER_BATCH
from .values import Error


_WRITE_TARGET = re.compile(
    r'\s*(?:INSERT\s+INTO|UPDATE|DELETE\s+FROM)\s+(?P<quote>"?)(?P<table>[a-z_][a-z_0-9]*)'
    r'(?P=quote)(?=\s|[;(]|$)', re.IGNORECASE,
)
_BULK_INSERT = re.compile(
    r'(\s*INSERT\s+INTO\s+[a-z_][a-z_0-9]*(?:\s*\([^)]*\))?)\s+VALUES\s*'
    r'\(\s*\?\s*(?:,\s*\?\s*)*\)\s*;?\s*', re.IGNORECASE,
)
_DML = frozenset({StatementType.INSERT, StatementType.UPDATE, StatementType.DELETE})
_READ = frozenset({StatementType.SELECT})
_WRITE = _DML | {StatementType.CREATE}


@dataclass(frozen=True)
class _Reference:
    child: str
    columns: tuple[str, ...]
    parent: str
    key: tuple[str, ...]

    def query(self, index):
        conditions = " AND ".join(f"c.{column} IS NOT NULL" for column in self.columns)
        equal = " AND ".join(f"c.{column} = p.{key}" for column, key in zip(self.columns, self.key, strict=True))
        return (
            f"(SELECT {index} FROM {self.child} c ANTI JOIN {self.parent} p ON {equal} "
            f"WHERE {conditions} LIMIT 1)"
        )


# DuckDB requires foreign key targets to exist at CREATE TABLE time. It can
# also reject an UPDATE to an indexed foreign key on a row referenced by
# another table. Keep the remaining checks at the same statement boundary
# using the manager's single write transaction.
_REFERENCES = (
    _Reference("runs", ("origin_run_id",), "runs", ("id",)),
    _Reference("runs", ("link_checkpoint_id",), "checkpoints", ("id",)),
    _Reference("runs", ("stop_request_id",), "requests", ("request_id",)),
    _Reference("stages", ("input_checkpoint_id",), "checkpoints", ("id",)),
    _Reference("stages", ("input_version_id",), "versions", ("version_id",)),
    _Reference(
        "stages", ("input_measurement_evaluation_id", "input_measurement_version_id", "input_measurement_sample_id"),
        "measurements", ("evaluation_id", "version_id", "sample_id"),
    ),
    _Reference(
        "evaluations",
        ("input_measurement_evaluation_id", "input_measurement_version_id", "input_measurement_sample_id"),
        "measurements", ("evaluation_id", "version_id", "sample_id"),
    ),
    _Reference("stages", ("input_blob_evaluation_id", "input_blob_name"), "evaluation_blobs", ("evaluation_id", "name")),
    _Reference(
        "evaluations", ("input_blob_evaluation_id", "input_blob_name"), "evaluation_blobs", ("evaluation_id", "name"),
    ),
    _Reference("judgments", ("corrects_id",), "judgments", ("id",)),
)


def require_engine():
    """Reject unsupported DuckDB installations before opening Store files."""
    version = duckdb.__version__
    release = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?(?:\+[\w.-]+)?", version)
    if release is None or not (2, 0, 1) <= tuple(map(int, release.groups())) < (3, 0, 0):
        raise Error(
            "unsupported_store",
            f"The Store requires DuckDB 2.0.1 or newer in the 2.x series, but found {version}. "
            "Reinstall automl and its dependencies in this Python environment.",
        )


def open_database(path, *, temp_directory=None, read_only=False):
    require_engine()
    config = {
        "threads": 2,
        "async_threads": 2,
        "storage_compatibility_version": "v1.4.0",
        "default_block_size": 16384,
        "enable_external_access": False,
        "autoinstall_known_extensions": False,
        "autoload_known_extensions": False,
        "lock_configuration": True,
    }
    if temp_directory is not None:
        config["temp_directory"] = str(temp_directory)
    return duckdb.connect(str(path), read_only=read_only, config=config)


def _check_references(connection, references):
    if not references:
        return
    checks = " UNION ALL ".join(reference.query(i) for i, reference in enumerate(references))
    row = connection.execute(f"SELECT * FROM ({checks}) AS violations LIMIT 1").fetchone()
    if row is not None:
        reference = references[row[0]]
        columns = ", ".join(reference.columns)
        raise duckdb.ConstraintException(
            f"Foreign key {reference.child}({columns}) has no match in {reference.parent}."
        )


def validate_references(connection):
    """Check the foreign keys implemented by the manager after a bulk conversion."""
    _check_references(connection, _REFERENCES)


def _affected_references(statement):
    if statement.type not in _DML:
        return ()
    target = _WRITE_TARGET.match(statement.query)
    if target is None:
        raise duckdb.InvalidInputException("Expected a Store table as the target of INSERT, UPDATE, or DELETE.")
    table = target["table"].lower()
    return tuple(
        reference for reference in _REFERENCES
        if (
            (statement.type != StatementType.DELETE and table == reference.child)
            or (statement.type != StatementType.INSERT and table == reference.parent)
        )
    )


class Backend:
    """A manager-owned connection for one transaction."""

    def __init__(self, connection):
        self.connection = connection
        self.failed = False

    def _require_active(self):
        if self.failed:
            raise duckdb.TransactionException("The Store transaction must be rolled back.")

    def _statements(self, writable, sql):
        statements = self.connection.extract_statements(sql)
        allowed = _READ | _WRITE if writable else _READ
        if not statements or any(statement.type not in allowed for statement in statements):
            raise duckdb.InvalidInputException("This statement is unavailable in the Store transaction.")
        return statements

    def execute(self, writable, sql, parameters=None, *, send_rows=None):
        self._require_active()
        try:
            statements = self._statements(writable, sql)
            if parameters and len(statements) != 1:
                raise duckdb.InvalidInputException("Store parameters require a single statement.")
            for statement in statements:
                references = _affected_references(statement)
                self.connection.execute(statement, parameters)
                if statement.type == StatementType.SELECT and statement is not statements[-1]:
                    continue
                columns = tuple(column[0] for column in self.connection.description or ())
                if statement.type == StatementType.SELECT and send_rows is not None:
                    rows = self.connection.fetchmany(ROWS_PER_BATCH)
                    while len(rows) == ROWS_PER_BATCH:
                        send_rows(rows)
                        rows = self.connection.fetchmany(ROWS_PER_BATCH)
                else:
                    rows = self.connection.fetchall()
                rowcount = -1
                if statement.type in _DML:
                    rowcount = rows[0][0] if columns == ("Count",) and rows else len(rows)
                    if rowcount:
                        _check_references(self.connection, references)
            return columns, rows, None, rowcount
        except duckdb.Error:
            self.failed = True
            raise

    def executemany(self, writable, sql, rows):
        self._require_active()
        try:
            statements = self._statements(writable, sql)
            if len(statements) != 1 or statements[0].type not in _DML:
                raise duckdb.InvalidInputException("Store executemany requires one DML statement.")
            statement = statements[0]
            references = _affected_references(statement)
            bulk = _BULK_INSERT.fullmatch(sql)
            rows = iter(rows)
            count = 0
            if bulk is not None:
                marks = len(statement.named_parameters)
                vectorized = bulk[1] + " SELECT " + ", ".join(["UNNEST(?)"] * marks)
                while batch := list(islice(rows, ROWS_PER_BATCH)):
                    if any(len(row) != marks for row in batch):
                        raise duckdb.InvalidInputException("Incorrect number of bulk insert parameters.")
                    parameters = [list(column) for column in zip(*batch, strict=True)]
                    count += self.connection.execute(vectorized, parameters).fetchone()[0]
            else:
                while batch := list(islice(rows, ROWS_PER_BATCH)):
                    self.connection.executemany(statement, batch)
                    count += len(batch)
            if count:
                _check_references(self.connection, references)
            return (), (), None, count
        except duckdb.Error:
            self.failed = True
            raise

    def commit(self):
        # COMMIT in an aborted DuckDB transaction can return normally after
        # rollback. Report success only when all operations succeeded.
        self._require_active()
        self.connection.commit()

    def rollback(self):
        self.connection.rollback()
        self.failed = False
