"""Accuracy and betting metrics for a walk-forward window."""

from __future__ import annotations

import numpy as np


def _binary_forecasts(prob, outcome) -> tuple[np.ndarray, np.ndarray]:
    """Validate paired forecasts before computing proper scoring rules."""
    p = np.asarray(prob, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if p.ndim != 1 or y.ndim != 1 or len(p) != len(y):
        raise ValueError("Scores require equally sized one-dimensional arrays")
    if not (np.isfinite(p).all() and np.isfinite(y).all()):
        raise ValueError("Scores require finite probabilities and outcomes")
    if ((p < 0) | (p > 1)).any() or (~np.isin(y, [0.0, 1.0])).any():
        raise ValueError("Scores require probabilities in [0, 1] and binary outcomes")
    return p, y


def log_loss(prob, outcome) -> float:
    p, y = _binary_forecasts(prob, outcome)
    if len(y) == 0:
        return float("nan")
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(prob, outcome) -> float:
    p, y = _binary_forecasts(prob, outcome)
    if len(y) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def flat_roi(wins, decimal_odds) -> float:
    outcomes = np.asarray(wins, dtype=float)
    prices = np.asarray(decimal_odds, dtype=float)
    if outcomes.ndim != 1 or prices.ndim != 1 or outcomes.shape != prices.shape:
        raise ValueError("ROI requires equally sized one-dimensional outcomes and prices")
    if not np.isfinite(outcomes).all() or not np.isin(outcomes, [0.0, 1.0]).all():
        raise ValueError("ROI requires settled binary outcomes")
    if not np.isfinite(prices).all() or (prices <= 1).any():
        raise ValueError("ROI requires finite decimal odds greater than 1")
    if len(outcomes) == 0:
        return float("nan")
    profit = np.where(outcomes == 1, prices - 1.0, -1.0)
    return float(profit.mean())


def max_drawdown(profits) -> float:
    series = np.asarray(profits, dtype=float)
    if series.ndim != 1 or not np.isfinite(series).all():
        raise ValueError("Drawdown requires a one-dimensional array of finite profits")
    if len(series) == 0:
        return 0.0
    # Include the initial bankroll: losing from the first bet is a drawdown.
    with np.errstate(over="ignore", invalid="ignore"):
        equity = np.concatenate(([0.0], np.cumsum(series)))
        if not np.isfinite(equity).all():
            raise ValueError("Drawdown cumulative equity must remain finite")
        peak = np.maximum.accumulate(equity)
        drawdowns = peak - equity
        if not np.isfinite(drawdowns).all():
            raise ValueError("Drawdown magnitude must remain finite")
    return float(np.max(drawdowns))


def calibration_table(prob, outcome, bins: int = 8) -> list[dict]:
    if not isinstance(bins, (int, np.integer)) or isinstance(bins, (bool, np.bool_)) or bins < 1:
        raise ValueError("Calibration bins must be a positive integer")
    p, y = _binary_forecasts(prob, outcome)
    if len(p) == 0:
        return []
    # Assign each forecast once, including p=1 in the final bin.
    # bincount avoids a full-array scan for every calibration bucket.
    edges = np.linspace(0, 1, bins + 1)
    bucket = np.minimum(np.searchsorted(edges, p, side="right") - 1, bins - 1)
    counts = np.bincount(bucket, minlength=bins)
    probability_sums = np.bincount(bucket, weights=p, minlength=bins)
    outcome_sums = np.bincount(bucket, weights=y, minlength=bins)
    return [
        {
            "bin_low": float(edges[i]),
            "bin_high": float(edges[i + 1]),
            "n": int(counts[i]),
            "mean_prob": float(probability_sums[i] / counts[i]),
            "frequency": float(outcome_sums[i] / counts[i]),
        }
        for i in range(bins)
        if counts[i]
    ]


def closing_line_value(bet_implied, close_implied) -> float | None:
    """Average change in implied probability for matched, recorded prices.

    Missing quotes may be represented by NaN, but malformed probabilities
    and unpaired arrays must not silently broadcast or contaminate CLV.
    """
    bet = np.asarray(bet_implied, dtype=float)
    close = np.asarray(close_implied, dtype=float)
    if bet.ndim != 1 or close.ndim != 1 or bet.shape != close.shape:
        raise ValueError("CLV requires equally sized one-dimensional price arrays")
    valid = np.isfinite(bet) & np.isfinite(close)
    if np.isinf(bet).any() or np.isinf(close).any():
        raise ValueError("CLV implied probabilities cannot be infinite")
    # Validate each available quote independently: a missing counterpart must not
    # hide a malformed recorded probability.
    if ((bet[np.isfinite(bet)] < 0) | (bet[np.isfinite(bet)] > 1)).any() or (
        (close[np.isfinite(close)] < 0) | (close[np.isfinite(close)] > 1)
    ).any():
        raise ValueError("CLV implied probabilities must be in [0, 1]")
    if not valid.any():
        return None
    return float(np.mean(close[valid] - bet[valid]))

def expected_calibration_error(prob, outcome, bins: int = 8) -> float:
    """Return count-weighted absolute calibration gap across probability bins.

    Empty samples return NaN, matching the proper-score empty-sample semantics.
    """
    rows = calibration_table(prob, outcome, bins=bins)
    if not rows:
        return float("nan")
    total = sum(row["n"] for row in rows)
    return float(sum(
        row["n"] * abs(row["mean_prob"] - row["frequency"])
        for row in rows
    ) / total)
