import pandas as pd
import pytest

from nba_sim.backtest.point_in_time import available_as_of, assert_no_future_inputs


def test_excludes_future_and_same_day_late_updates():
    rows = pd.DataFrame({
        "value": [1, 2, 3],
        "available_at": [
            "2026-10-21T23:00:00Z",
            "2026-10-22T17:00:00Z",
            "2026-10-22T23:00:00Z",
        ],
    })
    result = available_as_of(rows, "2026-10-22T18:00:00Z")
    assert result["value"].tolist() == [1, 2]
    with pytest.raises(ValueError, match="unavailable"):
        assert_no_future_inputs(rows, "2026-10-22T18:00:00Z")


def test_rejects_missing_provenance():
    with pytest.raises(ValueError, match="provenance"):
        available_as_of(pd.DataFrame({"value": [1]}), "2026-10-22T18:00:00Z")


def test_rejects_missing_timestamps_and_naive_cutoff():
    rows = pd.DataFrame({"available_at": [None]})
    with pytest.raises(ValueError, match="invalid"):
        available_as_of(rows, "2026-10-22T18:00:00Z")
    with pytest.raises(ValueError, match="timezone"):
        available_as_of(rows, "2026-10-22")


def test_non_strict_mode_drops_unknown_rows():
    rows = pd.DataFrame({"available_at": [None, "2026-10-21T10:00:00Z"]})
    assert len(available_as_of(rows, "2026-10-22T18:00:00Z", strict=False)) == 1


def _manifest():
    return pd.DataFrame([{
        "source": "injuries", "game_id": "game-1", "snapshot_id": "snap-1",
        "model_version": "v1", "observed_at": "2026-10-22T10:00:00Z",
        "available_at": "2026-10-22T10:05:00Z",
        "prediction_at": "2026-10-22T11:00:00Z",
    }])


def test_snapshot_manifest_accepts_auditable_pregame_input():
    from nba_sim.backtest.point_in_time import replay_inputs_as_of
    assert len(replay_inputs_as_of(_manifest(), "2026-10-22T11:00:00Z")) == 1


@pytest.mark.parametrize("column", ["observed_at", "available_at", "prediction_at"])
def test_snapshot_manifest_rejects_naive_timestamps(column):
    from nba_sim.backtest.point_in_time import validate_snapshot_manifest
    rows = _manifest()
    rows.loc[0, column] = "2026-10-22T10:00:00"
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_snapshot_manifest(rows)


def test_snapshot_manifest_rejects_future_or_duplicate_sources():
    from nba_sim.backtest.point_in_time import validate_snapshot_manifest
    rows = _manifest()
    rows.loc[0, "available_at"] = "2026-10-22T12:00:00Z"
    with pytest.raises(ValueError, match="strictly before prediction cutoff"):
        validate_snapshot_manifest(rows)
    rows = pd.concat([_manifest(), _manifest()], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_snapshot_manifest(rows)


def test_available_as_of_rejects_naive_and_date_only_source_times():
    rows = pd.DataFrame({
        "available_at": ["2026-10-22", "2026-10-22T10:00:00", "2026-10-22T10:00:00+11:00"]
    })
    with pytest.raises(ValueError, match="invalid availability"):
        available_as_of(rows, "2026-10-22T11:00:00Z")
    selected = available_as_of(rows, "2026-10-22T11:00:00Z", strict=False)
    assert selected.index.tolist() == [2]


def test_available_as_of_converts_explicit_offsets_to_utc():
    rows = pd.DataFrame({"available_at": [
        "2026-10-22T21:00:00+11:00",
        "2026-10-22T23:00:00+11:00",
    ]})
    selected = available_as_of(rows, "2026-10-22T11:00:00Z")
    assert selected.index.tolist() == [0]


def test_replay_selects_latest_snapshot_per_game_and_source():
    from nba_sim.backtest.point_in_time import replay_inputs_as_of

    base = _manifest().iloc[0].to_dict()
    older = {**base, "snapshot_id": "older",
             "observed_at": "2026-10-22T08:55:00Z",
             "available_at": "2026-10-22T09:00:00Z"}
    newer = {**base, "snapshot_id": "newer",
             "available_at": "2026-10-22T10:30:00Z"}
    other_source = {**base, "source": "roster", "snapshot_id": "roster"}
    other_game = {**base, "game_id": "game-2", "snapshot_id": "game2"}
    rows = pd.DataFrame([newer, other_game, older, other_source])
    selected = replay_inputs_as_of(rows, "2026-10-22T11:00:00Z")
    assert set(selected["snapshot_id"]) == {"newer", "roster", "game2"}
    reversed_selected = replay_inputs_as_of(rows.iloc[::-1], "2026-10-22T11:00:00Z")
    assert set(reversed_selected["snapshot_id"]) == set(selected["snapshot_id"])


def test_replay_excludes_snapshots_for_later_prediction_cutoffs():
    from nba_sim.backtest.point_in_time import replay_inputs_as_of

    rows = _manifest()
    rows.loc[0, "prediction_at"] = "2026-10-22T13:00:00Z"
    assert replay_inputs_as_of(rows, "2026-10-22T12:00:00Z").empty
    assert len(replay_inputs_as_of(rows, "2026-10-22T13:00:00Z")) == 1


def test_snapshot_manifest_requires_predictions_before_tipoff():
    from nba_sim.backtest.point_in_time import replay_inputs_as_of

    rows = _manifest()
    rows["game_start_at"] = "2026-10-22T12:00:00Z"
    assert len(replay_inputs_as_of(rows, "2026-10-22T11:00:00Z")) == 1

    rows.loc[0, "prediction_at"] = "2026-10-22T12:00:00Z"
    with pytest.raises(ValueError, match="precede game start"):
        replay_inputs_as_of(rows, "2026-10-22T13:00:00Z")


@pytest.mark.parametrize("bad_start", [None, "2026-10-22", "2026-10-22T12:00:00", "not-a-time"])
def test_snapshot_manifest_rejects_unverifiable_tipoff(bad_start):
    from nba_sim.backtest.point_in_time import validate_snapshot_manifest

    rows = _manifest()
    rows["game_start_at"] = bad_start
    with pytest.raises(ValueError, match="game_start_at"):
        validate_snapshot_manifest(rows)


@pytest.mark.parametrize("bad_cutoff", [None, "", "not-a-time", "2026-10-22", pd.NaT])
@pytest.mark.parametrize("with_provenance", [True, False])
def test_non_strict_filter_never_accepts_invalid_replay_cutoff(bad_cutoff, with_provenance):
    rows = pd.DataFrame({"available_at": ["2026-10-22T10:00:00Z"]}) if with_provenance else pd.DataFrame({"value": [1]})
    with pytest.raises(ValueError, match="prediction_time"):
        available_as_of(rows, bad_cutoff, strict=False)


def test_non_strict_filter_without_provenance_still_returns_empty_for_valid_cutoff():
    rows = pd.DataFrame({"value": [1]})
    assert available_as_of(rows, "2026-10-22T11:00:00Z", strict=False).empty


@pytest.mark.parametrize("column", ["observed_at", "available_at", "prediction_at"])
@pytest.mark.parametrize("invalid", ["not-a-time", "2026-13-99T10:00:00Z", object()])
def test_snapshot_manifest_reports_invalid_source_timestamp(column, invalid):
    from nba_sim.backtest.point_in_time import validate_snapshot_manifest

    rows = _manifest()
    # Pandas 3 infers a string extension dtype, which rejects arbitrary objects
    # before the manifest validator can inspect them.
    rows[column] = rows[column].astype(object)
    rows.at[0, column] = invalid
    with pytest.raises(ValueError, match=f"Invalid snapshot timestamp: {column}"):
        validate_snapshot_manifest(rows)

def test_replay_rejects_ambiguous_same_time_source_revisions():
    from nba_sim.backtest.point_in_time import replay_inputs_as_of

    base = _manifest().iloc[0].to_dict()
    first = {**base, "snapshot_id": "revision-a"}
    second = {**base, "snapshot_id": "revision-b"}
    rows = pd.DataFrame([first, second])
    with pytest.raises(ValueError, match="Ambiguous source revisions"):
        replay_inputs_as_of(rows, "2026-10-22T12:00:00Z")


 
def test_snapshot_manifest_rejects_availability_at_exact_prediction_time():
    from nba_sim.backtest.point_in_time import validate_snapshot_manifest

    rows = _manifest()
    rows.loc[0, "available_at"] = rows.loc[0, "prediction_at"]
    with pytest.raises(ValueError, match="strictly before prediction cutoff"):
        validate_snapshot_manifest(rows)



def test_available_as_of_excludes_equal_prediction_timestamp():
    rows = pd.DataFrame({
        "value": ["before", "simultaneous"],
        "available_at": [
            "2026-10-22T17:59:59Z",
            "2026-10-22T18:00:00Z",
        ],
    })
    selected = available_as_of(rows, "2026-10-22T18:00:00Z")
    assert selected["value"].tolist() == ["before"]


def test_allow_equal_is_opt_in_for_replay_cutoff_only():
    rows = pd.DataFrame({
        "prediction_at": [
            "2026-10-22T17:59:59Z",
            "2026-10-22T18:00:00Z",
            "2026-10-22T18:00:01Z",
        ]
    })
    cutoff = "2026-10-22T18:00:00Z"
    assert available_as_of(
        rows, cutoff, available_column="prediction_at", allow_equal=True
    ).index.tolist() == [0, 1]
    assert available_as_of(
        rows, cutoff, available_column="prediction_at"
    ).index.tolist() == [0]
