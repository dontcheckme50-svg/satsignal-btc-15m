import ast
import inspect
import textwrap
from threading import RLock

from app.models import ContractInfo, DashboardSnapshot, Scoreboard
from app.orchestrator import PredictorOrchestrator


def _snapshot(ticker):
    contract = ContractInfo(
        ticker=ticker,
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=1000.0,
        close_timestamp=1900.0,
        seconds_remaining=500.0,
        checkpoint_seconds_remaining=140.0,
        is_official_kalshi=True,
    )
    return DashboardSnapshot.model_construct(
        contract=contract,
        scoreboard=Scoreboard(),
        recent_predictions=[],
        recent_trades=[],
        checkpoint_predictions=[],
        checkpoint_scoreboard=[],
    )


def test_evaluation_does_not_load_dashboard_history_from_database():
    tree = ast.parse(textwrap.dedent(inspect.getsource(PredictorOrchestrator._evaluate_once_unlocked)))
    history_methods = {
        "get_scoreboard",
        "get_recent_predictions",
        "get_recent_trades",
        "get_checkpoint_predictions",
        "get_checkpoint_scoreboard",
    }
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in history_methods
    }
    assert called == set()


def test_background_history_publish_updates_all_dashboard_history_fields():
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator._state_lock = RLock()
    orchestrator.latest_snapshot = _snapshot("KXBTC15M-CURRENT")
    evaluated = orchestrator.latest_snapshot

    scoreboard = Scoreboard(total_predictions=12)
    recent_predictions = ["prediction"]
    recent_trades = ["trade"]
    checkpoint_predictions = ["checkpoint"]
    checkpoint_scoreboard = ["checkpoint-score"]

    published = orchestrator._publish_scoreboard_snapshot(
        evaluated,
        scoreboard,
        recent_predictions,
        recent_trades,
        checkpoint_predictions,
        checkpoint_scoreboard,
    )

    assert published.scoreboard.total_predictions == 12
    assert published.recent_predictions == recent_predictions
    assert published.recent_trades == recent_trades
    assert published.checkpoint_predictions == checkpoint_predictions
    assert published.checkpoint_scoreboard == checkpoint_scoreboard


def test_background_history_publish_never_rolls_back_to_an_older_contract():
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator._state_lock = RLock()
    current = _snapshot("KXBTC15M-NEWER")
    orchestrator.latest_snapshot = current

    returned = orchestrator._publish_scoreboard_snapshot(
        _snapshot("KXBTC15M-OLDER"),
        Scoreboard(total_predictions=99),
        [],
        [],
        [],
        [],
    )

    assert returned is current
    assert orchestrator.latest_snapshot.contract.ticker == "KXBTC15M-NEWER"
