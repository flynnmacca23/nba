"""Point-in-time checks for historical prediction inputs."""
from __future__ import annotations

import pandas as pd


def available_as_of(
    frame: pd.DataFrame,
    prediction_time: str | pd.Timestamp,
    *,
    available_column: str = "available_at",
    strict: bool = True,
    allow_equal: bool = False,
) -> pd.DataFrame:
    """Filter timestamped inputs at a forecast cutoff.

    Source availability is exclusive by default. allow_equal is reserved for
    matching a snapshot's own prediction_at to the requested replay cutoff.
    """
    try:
        cutoff = pd.Timestamp(prediction_time)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("prediction_time must be a valid timezone-aware timestamp") from exc
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("prediction_time must include a valid timezone")
    if available_column not in frame.columns:
        if strict:
            raise ValueError(f"Missing point-in-time provenance column: {available_column}")
        return frame.iloc[0:0].copy()

    def parse_stamp(value):
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError):
            return pd.NaT
        if pd.isna(stamp) or stamp.tzinfo is None:
            return pd.NaT
        return stamp.tz_convert("UTC")

    stamps = pd.Series(
        (parse_stamp(value) for value in frame[available_column]),
        index=frame.index,
        dtype="datetime64[ns, UTC]",
    )
    if strict and stamps.isna().any():
        raise ValueError("Missing or invalid availability timestamps")
    cutoff_utc = cutoff.tz_convert("UTC")
    eligible = stamps <= cutoff_utc if allow_equal else stamps < cutoff_utc
    return frame.loc[stamps.notna() & eligible].copy()


def assert_no_future_inputs(
    frame: pd.DataFrame,
    prediction_time: str | pd.Timestamp,
    *,
    available_column: str = "available_at",
) -> None:
    """Fail closed when a forecast uses unavailable historical inputs."""
    selected = available_as_of(frame, prediction_time, available_column=available_column)
    if len(selected) != len(frame):
        raise ValueError("Forecast contains data unavailable at prediction time")


def validate_snapshot_manifest(manifest: pd.DataFrame) -> None:
    """Validate immutable source metadata required for an auditable replay."""
    required = ("source", "observed_at", "available_at", "prediction_at", "game_id", "model_version", "snapshot_id")
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(f"Missing snapshot manifest columns: {', '.join(missing)}")
    for column in ("source", "game_id", "model_version", "snapshot_id"):
        if manifest[column].isna().any() or manifest[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing snapshot identity: {column}")
    timestamps = {}
    for column in ("observed_at", "available_at", "prediction_at"):
        raw = manifest[column]
        if raw.isna().any():
            raise ValueError(f"Missing snapshot timestamp: {column}")
        for value in raw:
            try:
                stamp = pd.Timestamp(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid snapshot timestamp: {column}") from exc
            if pd.isna(stamp) or stamp.tzinfo is None:
                raise ValueError(f"Snapshot timestamp must be timezone-aware: {column}")
        try:
            timestamps[column] = pd.to_datetime(raw, utc=True, errors="raise")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid snapshot timestamp: {column}") from exc
    if (timestamps["observed_at"] > timestamps["available_at"]).any():
        raise ValueError("Snapshot cannot be available before observation")
    if (timestamps["available_at"] >= timestamps["prediction_at"]).any():
        raise ValueError("Snapshot must be available strictly before prediction cutoff")
    if "game_start_at" in manifest.columns:
        raw = manifest["game_start_at"]
        if raw.isna().any():
            raise ValueError("Missing snapshot timestamp: game_start_at")
        for value in raw:
            try:
                stamp = pd.Timestamp(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Invalid snapshot timestamp: game_start_at") from exc
            if pd.isna(stamp) or stamp.tzinfo is None:
                raise ValueError("Snapshot timestamp must be timezone-aware: game_start_at")
        starts = pd.to_datetime(raw, utc=True, errors="raise")
        if (timestamps["prediction_at"] >= starts).any():
            raise ValueError("Snapshot prediction must precede game start")
    if manifest.duplicated(subset=["game_id", "source", "snapshot_id"]).any():
        raise ValueError("Duplicate snapshot identity")


def replay_inputs_as_of(manifest: pd.DataFrame, prediction_time: str | pd.Timestamp) -> pd.DataFrame:
    """Return the latest eligible snapshot per game and source."""
    validate_snapshot_manifest(manifest)
    eligible = available_as_of(manifest, prediction_time)
    eligible = available_as_of(
        eligible, prediction_time, available_column="prediction_at", allow_equal=True
    )
    if eligible.empty:
        return eligible
    ordered = eligible.assign(
        _available_utc=pd.to_datetime(eligible["available_at"], utc=True),
        _prediction_utc=pd.to_datetime(eligible["prediction_at"], utc=True),
    )
    ambiguous = ordered.duplicated(
        subset=["game_id", "source", "_available_utc", "_prediction_utc"],
        keep=False,
    )
    if ambiguous.any():
        raise ValueError("Ambiguous source revisions share the same availability and prediction timestamps")
    ordered = ordered.sort_values(
        ["_available_utc", "_prediction_utc", "snapshot_id"], kind="stable"
    )
    latest = ordered.drop_duplicates(["game_id", "source"], keep="last")
    return latest.drop(columns=["_available_utc", "_prediction_utc"]).sort_index()
