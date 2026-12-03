"""Small PostgreSQL connection adapter for the prediction ledger."""
from __future__ import annotations

import atexit
import threading

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout


_POOL_LOCK = threading.Lock()
_POOLS = {}
_POOL_MIN_SIZE = 0
_POOL_MAX_SIZE = 8
_POOL_TIMEOUT_SECONDS = 3.0


def _normalized_conninfo(database_url: str) -> str:
    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url += separator + "sslmode=require"
    return database_url


def _get_pool(database_url: str) -> ConnectionPool:
    conninfo = _normalized_conninfo(database_url)
    with _POOL_LOCK:
        pool = _POOLS.get(conninfo)
        if pool is None:
            pool = ConnectionPool(
                conninfo=conninfo,
                min_size=_POOL_MIN_SIZE,
                max_size=_POOL_MAX_SIZE,
                timeout=_POOL_TIMEOUT_SECONDS,
                kwargs={"row_factory": dict_row, "connect_timeout": 3},
                open=True,
            )
            _POOLS[conninfo] = pool
        return pool


def _close_pools() -> None:
    with _POOL_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception:
            pass


atexit.register(_close_pools)


class RowAdapter(dict):
    def __getitem__(self, key):
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)


class CursorAdapter:
    def __init__(self, cursor, lastrowid=None):
        self._cursor = cursor
        self.lastrowid = lastrowid
        self.rowcount = cursor.rowcount

    def fetchone(self):
        row = self._cursor.fetchone()
        return RowAdapter(row) if row is not None else None

    def fetchall(self):
        return [RowAdapter(row) for row in self._cursor.fetchall()]


class ConnectionAdapter:
    """Translate the ledger's qmark bind markers and expose insert IDs explicitly."""

    def __init__(self, connection, pool=None):
        self._connection = connection
        self._pool = pool
        self._returned = False

    def execute(self, sql, params=()):
        raw = sql.strip()
        # psycopg reserves percent signs for placeholders. Escape literal LIKE
        # wildcards before translating the ledger's qmark parameters.
        raw = raw.replace("%", "%%").replace("?", "%s")
        is_insert = raw.upper().startswith("INSERT INTO")
        if is_insert and " RETURNING " not in raw.upper():
            raw += " RETURNING id"
        cursor = self._connection.execute(raw, params or ())
        inserted_id = None
        if is_insert and cursor.rowcount:
            returned = cursor.fetchone()
            if returned:
                inserted_id = returned["id"]
        return CursorAdapter(cursor, inserted_id)

    def executescript(self, script):
        for statement in script.split(";"):
            if statement.strip():
                self.execute(statement)

    def commit(self):
        self._connection.commit()

    def rollback(self):
        self._connection.rollback()

    def close(self):
        if self._returned:
            return
        self._returned = True
        if self._pool is not None:
            self._pool.putconn(self._connection)
        else:
            self._connection.close()


def connect(database_url: str) -> ConnectionAdapter:
    """Borrow a TLS-required PostgreSQL connection from the process pool."""
    pool = _get_pool(database_url)
    try:
        connection = pool.getconn(timeout=_POOL_TIMEOUT_SECONDS)
    except PoolTimeout as exc:
        # Preserve the adapter's established connection-failure contract for
        # health checks and callers that expect psycopg OperationalError.
        raise psycopg.OperationalError("PostgreSQL connection unavailable") from exc
    return ConnectionAdapter(connection, pool=pool)
