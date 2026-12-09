"""Store transaction results and transactional integer allocation."""

from collections import deque
from dataclasses import dataclass
from itertools import islice

from .values import Error


ROWS_PER_BATCH = 16_384


@dataclass(frozen=True, slots=True)
class Row:
    """A result row addressed by its column name or position."""

    _columns: tuple
    _values: tuple

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                key = self._columns.index(key)
            except ValueError as error:
                raise IndexError(f"No column named {key!r}") from error
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def keys(self):
        return list(self._columns)


class Cursor:
    def __init__(self, columns, rows, lastrowid, rowcount):
        self._columns = tuple(columns)
        self._rows = rows if isinstance(rows, deque) else deque(rows)
        self.lastrowid = lastrowid
        self.rowcount = rowcount

    def __iter__(self):
        return self

    def __next__(self):
        if not self._rows:
            raise StopIteration
        return Row(self._columns, self._rows.popleft())

    def fetchone(self):
        return next(self, None)

    def fetchmany(self, size=1):
        return list(islice(self, size))

    def fetchall(self):
        return list(self)


def allocate_ids(db, table, count=1):
    """Reserve consecutive IDs in this transaction and return the first."""
    if count < 0:
        raise ValueError("An ID reservation cannot have a negative size.")
    if count == 0:
        return 0
    row = db.execute(
        "UPDATE store_ids SET last_value = last_value + ? WHERE table_name = ? RETURNING last_value",
        (count, table),
    ).fetchone()
    if row is None:
        raise Error("invalid_store", f"Missing ID allocator for {table}.")
    return row[0] - count + 1
