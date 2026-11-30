"""Safety checks that keep pytest away from the application's database."""
from __future__ import annotations

from urllib.parse import unquote, urlsplit


def _database_identity(database_url: str) -> tuple:
    """Return a credential-free identity for a PostgreSQL database target.

    Supabase's direct and pooler endpoints have different hostnames. Normalize
    their project reference so using a pooler URL cannot bypass the guard.
    """
    parsed = urlsplit(database_url)
    if parsed.scheme not in ("postgres", "postgresql"):
        raise ValueError("Database URL must use postgres:// or postgresql://")

    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Database URL must include a PostgreSQL host")

    port = parsed.port or 5432
    database = unquote(parsed.path.lstrip("/"))

    project_ref = None
    if host.startswith("db.") and host.endswith(".supabase.co"):
        project_ref = host[len("db.") : -len(".supabase.co")]
    elif host.endswith(".pooler.supabase.com"):
        username = unquote(parsed.username or "")
        # Supabase pooler usernames conventionally use postgres.<project-ref>.
        if "." in username:
            project_ref = username.rsplit(".", 1)[-1]

    if project_ref:
        return ("supabase", project_ref.lower(), database)

    return ("postgres", host, port, database)


def ensure_test_database_isolated(
    test_database_url: str, application_database_url: str | None
) -> None:
    """Fail closed when pytest is configured to clear the app's database."""
    if not test_database_url:
        raise RuntimeError("TEST_DATABASE_URL is required for tests.")

    test_identity = _database_identity(test_database_url)
    if application_database_url:
        application_identity = _database_identity(application_database_url)
        if test_identity == application_identity:
            raise RuntimeError(
                "Unsafe test database configuration: TEST_DATABASE_URL points "
                "to the same PostgreSQL database as DATABASE_URL. Tests truncate "
                "SATSignal tables, so use a separate disposable database/project."
            )
