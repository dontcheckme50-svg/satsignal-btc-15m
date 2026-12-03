from app import postgres_compat


class FakeConnection:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


class FakePool:
    def __init__(self, connection=None):
        self.connection = connection or FakeConnection()
        self.borrowed = []
        self.returned = []

    def getconn(self, timeout=None):
        self.borrowed.append(timeout)
        return self.connection

    def putconn(self, connection):
        self.returned.append(connection)


def test_connect_borrows_and_returns_connection_to_pool(monkeypatch):
    raw = FakeConnection()
    pool = FakePool(raw)
    monkeypatch.setattr(postgres_compat, "_get_pool", lambda _url: pool)

    conn = postgres_compat.connect("postgresql://test/db")
    conn.commit()
    conn.rollback()
    conn.close()
    conn.close()

    assert pool.borrowed == [postgres_compat._POOL_TIMEOUT_SECONDS]
    assert raw.commits == 1
    assert raw.rollbacks == 1
    assert pool.returned == [raw]
    assert raw.closed is False


def test_pool_is_reused_for_same_conninfo(monkeypatch):
    created = []

    class StubPool:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(postgres_compat, "ConnectionPool", StubPool)
    original = dict(postgres_compat._POOLS)
    try:
        postgres_compat._POOLS.clear()
        first = postgres_compat._get_pool("postgresql://example/db")
        second = postgres_compat._get_pool("postgresql://example/db")

        assert first is second
        assert len(created) == 1
        assert first.kwargs["min_size"] == 0
        assert first.kwargs["max_size"] == 8
        assert first.kwargs["timeout"] == 3.0
        assert first.kwargs["conninfo"].endswith("?sslmode=require")
        assert first.kwargs["kwargs"]["connect_timeout"] == 3
    finally:
        postgres_compat._POOLS.clear()
        postgres_compat._POOLS.update(original)



def test_pool_timeout_preserves_operational_error(monkeypatch):
    class TimedOutPool:
        def getconn(self, timeout=None):
            from psycopg_pool import PoolTimeout
            raise PoolTimeout("pool checkout timed out")

    monkeypatch.setattr(postgres_compat, "_get_pool", lambda _url: TimedOutPool())

    try:
        postgres_compat.connect("postgresql://test/db")
    except postgres_compat.psycopg.OperationalError as exc:
        assert "connection unavailable" in str(exc)
    else:
        raise AssertionError("Expected OperationalError for unavailable connection")

def test_ledger_returns_borrowed_connection_after_transaction_error(monkeypatch):
    from app.database import PredictionLedger

    raw = FakeConnection()
    pool = FakePool(raw)
    monkeypatch.setattr(postgres_compat, "_get_pool", lambda _url: pool)
    ledger = object.__new__(PredictionLedger)
    ledger.database_url = "postgresql://test/db"

    try:
        with ledger._connection():
            raise RuntimeError("simulated ledger operation failure")
    except RuntimeError as exc:
        assert "simulated ledger operation failure" in str(exc)
    else:
        raise AssertionError("Expected simulated ledger operation failure")

    assert raw.rollbacks == 1
    assert raw.commits == 0
    assert pool.returned == [raw]
