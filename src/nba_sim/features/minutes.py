"""Minutes allocation. The night fills 240 from the players on the team."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MinutePlayer:
    player_id: int
    mean: float
    std: float
    available: bool


def rotation_player_ids(players) -> set[int]:
    """Every available player with a minute prior.

    How many of them actually play is already in the prior. A coach who plays
    eight leaves the next man at a spot minute. A coach who plays eleven keeps
    that eleventh man. Neither decision is a league-wide cut after ten.
    """
    return {
        player.player_id
        for player in players
        if player.available and player.minutes_mean > 0
    }


def fill_night(
    means: np.ndarray,
    target: float = 240.0,
    order_by: np.ndarray | None = None,
) -> np.ndarray:
    """Give the 240 minutes to the largest roles first.

    A player keeps his own number until the minutes run out. The next man
    takes what is left. A sheet that already fits stays as it is. When
    ``order_by`` is set, the fill walks that ranking instead of the noisy
    amounts, so a soft star draw cannot lose his slot to a hot bench draw.
    """
    if not np.isfinite(target) or target <= 0:
        raise ValueError("minute fill target must be finite and positive")
    values = np.asarray(means, dtype=float)
    if values.ndim not in (1, 2) or not np.isfinite(values).all():
        raise ValueError("minute fill means must be finite one- or two-dimensional values")
    single = values.ndim == 1
    if single:
        values = values.reshape(1, -1)
    values = np.clip(values, 0.0, None)
    ranking = values if order_by is None else np.asarray(order_by, dtype=float)
    if ranking.ndim == 1:
        ranking = ranking.reshape(1, -1)
    if ranking.shape != values.shape:
        ranking = np.broadcast_to(ranking, values.shape)
    if not np.isfinite(ranking).all():
        raise ValueError("minute fill ranking must be finite")
    out = np.zeros_like(values)
    order = np.argsort(-ranking, axis=1, kind="stable")
    for row, indexes in enumerate(order):
        remaining = float(target)
        for index in indexes:
            role = float(values[row, index])
            if role <= 0.0 or remaining <= 1e-9:
                continue
            take = min(role, remaining)
            out[row, index] = take
            remaining -= take
    if single:
        return out[0]
    return out


def _capped_redistribute(
    base: np.ndarray,
    weights: np.ndarray,
    fallback_weights: np.ndarray,
    eligible: np.ndarray,
    target: float,
) -> np.ndarray:
    """Top up a base allocation without exceeding each player's minute cap."""
    base = np.asarray(base, dtype=float)
    weights = np.asarray(weights, dtype=float)
    fallback_weights = np.asarray(fallback_weights, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    if (
        base.ndim != 2
        or weights.shape != base.shape
        or fallback_weights.shape != base.shape
        or eligible.shape != (base.shape[1],)
    ):
        raise ValueError("minute allocation arrays have incompatible shapes")
    if not (
        np.isfinite(base).all()
        and np.isfinite(weights).all()
        and np.isfinite(fallback_weights).all()
    ):
        raise ValueError("minute allocation arrays must be finite")
    if (base < -1e-9).any() or (weights < -1e-9).any() or (fallback_weights < -1e-9).any():
        raise ValueError("minute allocation arrays must be nonnegative")

    n_sims, n_players = base.shape
    # A regulation player is capped at 48. If target includes overtime,
    # scale that ceiling by the game's total team-minute target.
    cap = max(48.0, float(target) / 5.0)
    required = int(np.ceil(float(target) / cap - 1e-12))
    if int(eligible.sum()) < required:
        raise ValueError(
            f"at least {required} available players are required to allocate "
            f"{target:g} team minutes with a {cap:g}-minute individual limit"
        )

    out = np.where(eligible[None, :], np.minimum(base, cap), 0.0)
    remaining = np.maximum(float(target) - out.sum(axis=1), 0.0)
    capacity = np.where(eligible[None, :], cap - out, 0.0)

    for _ in range(n_players):
        pending = remaining > 1e-8
        if not pending.any():
            break
        open_slots = capacity > 1e-8
        current_weights = np.where(open_slots, np.maximum(weights, 0.0), 0.0)
        weight_sums = current_weights.sum(axis=1)

        use_fallback = pending & (weight_sums <= 1e-12)
        if use_fallback.any():
            current_weights[use_fallback] = np.where(
                open_slots[use_fallback],
                np.maximum(fallback_weights[use_fallback], 0.0),
                0.0,
            )
            weight_sums = current_weights.sum(axis=1)

        use_capacity = pending & (weight_sums <= 1e-12)
        if use_capacity.any():
            current_weights[use_capacity] = capacity[use_capacity]
            weight_sums = current_weights.sum(axis=1)

        shares = np.zeros_like(out)
        shares[pending] = (
            remaining[pending, None]
            * current_weights[pending]
            / weight_sums[pending, None]
        )
        additions = np.minimum(shares, capacity)
        out += additions
        capacity -= additions
        remaining = np.maximum(remaining - additions.sum(axis=1), 0.0)

    if (remaining > 1e-6).any():
        raise ValueError("minute allocation could not satisfy the team-minute target")
    return out


def _validate_minute_players(players: list[MinutePlayer]) -> None:
    for player in players:
        if not isinstance(player.available, (bool, np.bool_)):
            raise ValueError("minute player availability must be boolean")
        if (
            isinstance(player.player_id, (bool, np.bool_))
            or not isinstance(player.player_id, (int, np.integer))
            or player.player_id < 0
        ):
            raise ValueError("minute player IDs must be nonnegative integers")
    if len({int(p.player_id) for p in players}) != len(players):
        raise ValueError("minute player IDs must be unique")
    for player in players:
        for value in (player.mean, player.std):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError("minute priors must be finite numeric values and nonnegative")


def draw_night_minutes(
    players: list[MinutePlayer],
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a regulation rotation, conserving 240 team minutes.

    The role order still determines the initial fill, so a hot bench draw
    cannot take a star's slot. Any minutes left by a short active rotation are
    redistributed by prior role, with a 48-minute per-player regulation cap.
    """
    if isinstance(n_sims, (bool, np.bool_)) or not isinstance(n_sims, (int, np.integer)) or n_sims < 1:
        raise ValueError("n_sims must be a positive integer")
    _validate_minute_players(players)

    n = len(players)
    means = np.array([p.mean if p.available else 0.0 for p in players], dtype=float)
    stds = np.array([max(0.0, p.std) if p.available else 0.0 for p in players], dtype=float)
    if float(means.sum()) <= 0:
        available = np.array([p.available for p in players], dtype=bool)
        if not available.any():
            return np.zeros((n_sims, n), dtype=float)
        # Missing priors are not evidence that every active player gets zero
        # minutes. Use a neutral equal-role fallback, then let the same
        # feasibility check enforce the five-player regulation minimum.
        means = np.where(available, 240.0 / int(available.sum()), 0.0)
        stds[:] = 0.0

    # Do not let an invalidly high prior crowd the rest of the rotation out.
    targets = fill_night(np.minimum(means, 48.0))
    eligible = targets > 0.0
    stds[~eligible] = 0.0
    raw = rng.normal(targets, stds, size=(n_sims, n))
    raw = np.clip(raw, 0.0, 44.0)
    raw[:, ~eligible] = 0.0
    base = fill_night(raw, order_by=targets)
    prior_weights = np.broadcast_to(targets, raw.shape)
    return _capped_redistribute(base, prior_weights, prior_weights, eligible, 240.0)


def allocate_minutes(
    players: list[MinutePlayer],
    n_sims: int,
    target: float = 240.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw minutes with team conservation and a regulation player-minute cap.

    Unavailable players stay at zero. Active players absorb redistributed
    minutes, but an impossible roster fails closed instead of exceeding 48.
    """
    if isinstance(n_sims, (bool, np.bool_)) or not isinstance(n_sims, (int, np.integer)) or n_sims < 1:
        raise ValueError("n_sims must be a positive integer")
    if not np.isfinite(target) or target <= 0:
        raise ValueError("target must be finite and positive")
    _validate_minute_players(players)
    if rng is None:
        rng = np.random.default_rng(seed)

    n = len(players)
    available = np.array([p.available for p in players], dtype=bool)
    if not available.any():
        return np.zeros((n_sims, n), dtype=float)

    means = np.array([p.mean if available[i] else 0.0 for i, p in enumerate(players)], dtype=float)
    stds = np.array([max(0.0, p.std) if available[i] else 0.0 for i, p in enumerate(players)], dtype=float)
    if float(means.sum()) <= 0:
        means = np.where(available, target / int(available.sum()), 0.0)
        stds = np.zeros(n, dtype=float)

    raw = rng.normal(means, stds, size=(n_sims, n))
    raw = np.clip(raw, 0.0, 46.0)
    raw[:, ~available] = 0.0
    fallback = np.broadcast_to(means, raw.shape)
    return _capped_redistribute(np.zeros_like(raw), raw, fallback, available, target)
