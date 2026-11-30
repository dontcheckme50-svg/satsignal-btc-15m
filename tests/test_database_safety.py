import pytest

from app.database_safety import ensure_test_database_isolated


def test_rejects_same_database_even_when_credentials_differ():
    app_url = "postgresql://app_user:app_secret@db.project123.supabase.co:5432/postgres"
    test_url = "postgresql://test_user:test_secret@db.project123.supabase.co:5432/postgres"

    with pytest.raises(RuntimeError, match="same PostgreSQL database"):
        ensure_test_database_isolated(test_url, app_url)


def test_rejects_same_supabase_project_across_direct_and_pooler_urls():
    app_url = "postgresql://postgres:secret@db.project123.supabase.co:5432/postgres"
    test_url = (
        "postgresql://postgres.project123:secret@aws-0-us-east-1.pooler.supabase.com:6543/postgres"
    )

    with pytest.raises(RuntimeError, match="same PostgreSQL database"):
        ensure_test_database_isolated(test_url, app_url)


def test_allows_separate_supabase_projects():
    app_url = "postgresql://postgres:secret@db.production123.supabase.co:5432/postgres"
    test_url = "postgresql://postgres:secret@db.test456.supabase.co:5432/postgres"

    ensure_test_database_isolated(test_url, app_url)


def test_allows_separate_local_databases():
    app_url = "postgresql://app:secret@localhost:5432/satsignal"
    test_url = "postgresql://test:secret@localhost:5432/satsignal_test"

    ensure_test_database_isolated(test_url, app_url)


def test_rejects_invalid_test_database_scheme():
    with pytest.raises(ValueError, match="postgres"):
        ensure_test_database_isolated("sqlite:///tmp/test.db", None)


def test_requires_test_database_url():
    with pytest.raises(RuntimeError, match="TEST_DATABASE_URL is required"):
        ensure_test_database_isolated("", None)
