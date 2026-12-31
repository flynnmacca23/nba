import pandas as pd

from nba_sim.backtest.walkforward import empty_player_props


def _prop():
    return {
        "market": "player_points",
        "game_id": "g1",
        "source": "archived_book",
        "player_id": 23,
        "snapshot_id": "s1",
        "model_version": "v1",
        "selection": "over",
        "line": 24.5,
        "side": "over",
        "observed_at": "2026-01-02T16:55:00Z",
        "available_at": "2026-01-02T17:00:00Z",
        "prediction_at": "2026-01-02T17:10:00Z",
        "game_start_at": "2026-01-02T18:00:00Z",
        "model_prob": 0.7,
        "outcome": 1,
    }


def test_player_prop_scoring_rejects_missing_optional_line_identity():
    prop = _prop()
    prop["line"] = None
    result = empty_player_props(pd.DataFrame([prop]))
    assert result["status"] == "unevaluable"
    assert result["n_bets"] == 0
    assert result["message"] == "Missing prop identity: line"


def test_player_prop_scoring_accepts_complete_line_identity():
    result = empty_player_props(pd.DataFrame([_prop()]))
    assert result["status"] == "ok"
    assert result["n_bets"] == 1
