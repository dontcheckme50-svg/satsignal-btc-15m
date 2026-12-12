import os
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Load .env before capturing DATABASE_URL. The production/app target must be
# remembered before tests replace DATABASE_URL with the disposable test target.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app.database_safety import ensure_test_database_isolated

APPLICATION_DATABASE_URL = os.getenv("DATABASE_URL")
TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
ensure_test_database_isolated(TEST_DATABASE_URL, APPLICATION_DATABASE_URL)

# All test modules import the application only after this replacement.
os.environ["DATABASE_URL"] = TEST_DATABASE_URL


@pytest.fixture(scope="session", autouse=True)
def initialize_test_schema():
    """Create the isolated PostgreSQL schema before any per-test cleanup."""
    from app.database import PredictionLedger

    PredictionLedger()


@pytest.fixture(autouse=True)
def clear_test_ledger():
    """Every test gets an empty ledger in the dedicated test database only."""
    from app.postgres_compat import connect

    conn = connect(TEST_DATABASE_URL)
    try:
        conn.execute(
            "TRUNCATE TABLE predictions, prediction_observations, checkpoint_predictions, "
            "radar_leadership_raw_observations, absorption_reversal_observations, "
            "settlement_win_radar_observations, forecast_locks, trades, "
            "multi_exchange_reference RESTART IDENTITY CASCADE"
        )
        conn.commit()
    finally:
        conn.close()
