from app.postgres_compat import ConnectionAdapter


class FakeCursor:
    def __init__(self, rows, rowcount):
        self._rows = list(rows)
        self.rowcount = rowcount

    def fetchone(self):
        return self._rows.pop(0) if self._rows else None

    def fetchall(self):
        rows, self._rows = self._rows, []
        return rows


class FakeConnection:
    def __init__(self, cursor):
        self.cursor = cursor
        self.executed_sql = None
        self.executed_params = None

    def execute(self, sql, params=()):
        self.executed_sql = sql
        self.executed_params = params
        return self.cursor


def test_insert_returning_row_is_preserved_for_integrity_verification():
    returned_row = {
        "id": 731,
        "timestamp_iso": "2026-12-12 12:34:56 UTC",
        "epoch_ts": 1797088496.25,
    }
    raw_connection = FakeConnection(FakeCursor([returned_row], rowcount=1))
    connection = ConnectionAdapter(raw_connection)

    cursor = connection.execute(
        "INSERT INTO predictions (timestamp_iso, epoch_ts) "
        "VALUES (?, ?) RETURNING id, timestamp_iso, epoch_ts",
        ("2026-12-12 12:34:56 UTC", 1797088496.25),
    )

    assert cursor.rowcount == 1
    assert cursor.lastrowid == 731
    # The adapter may inspect RETURNING to obtain lastrowid, but the complete
    # row must remain available to the caller without issuing another SELECT.
    assert cursor.fetchone() == returned_row
    assert cursor.fetchone() is None
    assert "RETURNING id, timestamp_iso, epoch_ts" in raw_connection.executed_sql
    assert raw_connection.executed_params == (
        "2026-12-12 12:34:56 UTC",
        1797088496.25,
    )


def test_automatic_insert_id_returning_remains_available_to_existing_callers():
    raw_connection = FakeConnection(FakeCursor([{"id": 19}], rowcount=1))
    connection = ConnectionAdapter(raw_connection)

    cursor = connection.execute(
        "INSERT INTO trades (mode) VALUES (?)",
        ("paper",),
    )

    assert cursor.lastrowid == 19
    assert cursor.fetchone() == {"id": 19}
    assert raw_connection.executed_sql.endswith("RETURNING id")


def test_insert_without_returned_row_does_not_invent_an_id():
    raw_connection = FakeConnection(FakeCursor([], rowcount=0))
    connection = ConnectionAdapter(raw_connection)

    cursor = connection.execute(
        "INSERT INTO predictions (contract_ticker) VALUES (?) "
        "ON CONFLICT DO NOTHING RETURNING id, timestamp_iso, epoch_ts",
        ("KXBTC15M-26DEC120000-00",),
    )

    assert cursor.rowcount == 0
    assert cursor.lastrowid is None
    assert cursor.fetchone() is None
