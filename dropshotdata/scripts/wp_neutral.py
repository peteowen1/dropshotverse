"""Dual-Track Tennis In-Match Win Probability: Scoreboard-Only ``wp_neutral`` + ``wpa_neutral``.

Provides an exact scoreboard-only Markov / dynamic-programming win probability
(``wp_neutral``) that uses ONLY the live scoreboard state (sets, games, points,
server, format, deciding-set tiebreak rule) and a neutral tour/surface average
serve-point win probability ``p_srv_avg`` — with ZERO player-identity inputs.

Why Dual-Track WP exists alongside player-aware ``wp_full``:
  - ``wp_full`` (``inmatch_seeding.seeded_probability`` / ``wp_full``) blends
    pre-match player strength with the live score for calibrated live
    forecasting and pricing.
  - ``wp_neutral`` sets both players' serve-point win probability to the exact
    same tour/surface average ``p_srv_avg``. At 0-0 in Set 1, ``wp_neutral`` is
    identically ``0.500`` regardless of player rankings. Computing Win
    Probability Added (``wpa_neutral``) from ``wp_neutral`` ensures fair
    clutch/WPA player credit across heavy favourites and underdogs (an underdog
    converting a break point at 4-4 in Set 3 earns the exact same WPA as a
    No. 1 seed in the identical scoreboard state).

Exact mathematical properties guaranteed and unit-tested:
  - Symmetry: ``wp_neutral(0, 0, 0, 0, True) == wp_neutral(0, 0, 0, 0, False) == 0.5``
    for any ``p_srv_avg in (0, 1)``, Bo3/Bo5, and 7-pt/10-pt deciding tiebreak.
  - Antisymmetry: swapping P1 <-> P2 (sets, games, points, server) sums to ``1.0``
    to machine precision.
  - Zero-sum WPA: ``wpa_p1 + wpa_p2 == 0.0`` on every point.
  - Exact martingale property under ``p_srv_avg``:
    ``E[wpa_p1 | p_srv_avg] == 0.0`` on every non-terminal state.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable

from ticket09_live_modes import (
    p_match_from_state,
    parse_game_score,
    point_count,
    set_is_decided,
)

# Neutral tour-level serve-point win probabilities (main-draw US Open tape,
# matching inmatch_seeding.SERVE_BASE).
TOUR_SERVE_AVG: dict[str, float] = {
    "atp": 0.627564,
    "wta": 0.578741,
}

# Surface-specific tour-average serve-point win probabilities
# (matching deriv_dispersion_model.BASE_SPW_BY_TOUR_SURFACE).
SURFACE_SERVE_AVG: dict[tuple[str, str], float] = {
    ("atp", "clay"): 0.618,
    ("atp", "hard"): 0.642,
    ("atp", "grass"): 0.669,
    ("atp", "carpet"): 0.660,
    ("wta", "clay"): 0.541,
    ("wta", "hard"): 0.568,
    ("wta", "grass"): 0.594,
    ("wta", "carpet"): 0.585,
}


def resolve_neutral_serve_prob(
    tour: str = "atp",
    surface: str | None = None,
    p_srv_avg: float | None = None,
) -> float:
    """Resolve the neutral serve-point win probability ``p_srv_avg``.

    Uses explicit ``p_srv_avg`` when supplied; otherwise looks up
    ``(tour, surface)`` in ``SURFACE_SERVE_AVG`` and falls back to
    ``TOUR_SERVE_AVG[tour]``. Never touches player identity.
    """
    if p_srv_avg is not None:
        p = float(p_srv_avg)
        if not (0.0 < p < 1.0):
            raise ValueError(f"p_srv_avg must be strictly in (0, 1); got {p!r}")
        return p

    t_key = str(tour).strip().lower()
    if t_key not in TOUR_SERVE_AVG:
        raise ValueError(f"Unknown tour {tour!r}; expected one of {sorted(TOUR_SERVE_AVG)}")

    if surface is not None and str(surface).strip():
        s_key = str(surface).strip().lower()
        if (t_key, s_key) in SURFACE_SERVE_AVG:
            return SURFACE_SERVE_AVG[(t_key, s_key)]
    return TOUR_SERVE_AVG[t_key]


def _validate_state(
    sets1: int,
    sets2: int,
    games1: int,
    games2: int,
    best_of: int,
    points1: int,
    points2: int,
) -> tuple[int, int, int, int, int, int, int]:
    bo = int(best_of)
    if bo not in (3, 5):
        raise ValueError(f"best_of must be 3 or 5; got {best_of!r}")
    s1, s2 = int(sets1), int(sets2)
    g1, g2 = int(games1), int(games2)
    pt1, pt2 = int(points1), int(points2)
    if min(s1, s2, g1, g2, pt1, pt2) < 0:
        raise ValueError(
            f"Score components must be non-negative; got "
            f"sets=({s1},{s2}) games=({g1},{g2}) points=({pt1},{pt2})"
        )
    return s1, s2, g1, g2, bo, pt1, pt2


@lru_cache(maxsize=262144)
def _wp_neutral_cached(
    p_srv_key: float,
    sets1: int,
    sets2: int,
    games1: int,
    games2: int,
    p1_serves: bool,
    best_of: int,
    points1: int,
    points2: int,
    deciding_tb_10: bool,
) -> float:
    need = 2 if best_of == 3 else 3
    if sets1 >= need:
        return 1.0
    if sets2 >= need:
        return 0.0
    return float(
        p_match_from_state(
            p_srv_key,
            p_srv_key,
            sets1,
            sets2,
            games1,
            games2,
            p1_serves,
            best_of,
            points1=points1,
            points2=points2,
            deciding_tb_10=deciding_tb_10,
        )
    )


def wp_neutral(
    sets1: int,
    sets2: int,
    games1: int,
    games2: int,
    p1_serves: bool,
    best_of: int = 3,
    points1: int = 0,
    points2: int = 0,
    *,
    tour: str = "atp",
    surface: str | None = None,
    p_srv_avg: float | None = None,
    deciding_tb_10: bool = False,
) -> float:
    """Exact scoreboard-only neutral win probability for Player 1.

    Evaluates the exact point/game/tiebreak/set/match Markov recursion with
    both players holding identical serve-point win probability ``p_srv_avg``
    (surface/tour average) and zero player-identity inputs.

    Parameters
    ----------
    sets1, sets2 : int
        Completed sets won by Player 1 and Player 2.
    games1, games2 : int
        Games won in the current set by Player 1 and Player 2.
    p1_serves : bool
        Whether Player 1 serves the next point (current game server, or next
        tiebreak point server when ``games1 == 6 and games2 == 6``).
    best_of : int, default 3
        Match format: ``3`` or ``5``.
    points1, points2 : int, default 0
        Points won in the current game (0/1/2/3/4 for 0/15/30/40/AD) or
        current tiebreak (0, 1, 2, ...).
    tour : str, default "atp"
        Tour identifier (``"atp"`` or ``"wta"``), ignored if ``p_srv_avg`` is set.
    surface : str or None, default None
        Surface name (``"Hard"``, ``"Clay"``, ``"Grass"``, ``"Carpet"``).
    p_srv_avg : float or None, default None
        Explicit neutral serve-point win probability in ``(0, 1)``.
    deciding_tb_10 : bool, default False
        If ``True``, uses a 10-point match tiebreak at 6-6 in the deciding set
        (post-2022 Grand Slam rule).

    Returns
    -------
    float
        Neutral win probability for Player 1 in ``[0.0, 1.0]``.
    """
    s1, s2, g1, g2, bo, pt1, pt2 = _validate_state(
        sets1, sets2, games1, games2, best_of, points1, points2
    )
    p_srv = resolve_neutral_serve_prob(tour=tour, surface=surface, p_srv_avg=p_srv_avg)
    return _wp_neutral_cached(
        round(p_srv, 6),
        s1,
        s2,
        g1,
        g2,
        bool(p1_serves),
        bo,
        pt1,
        pt2,
        bool(deciding_tb_10),
    )


def _advance_point_state(
    sets1: int,
    sets2: int,
    games1: int,
    games2: int,
    p1_serves: bool,
    p1_won_point: bool,
    best_of: int,
    points1: int,
    points2: int,
    deciding_tb_10: bool,
) -> tuple[int, int, int, int, bool, int, int]:
    """Exact deterministic tennis scoreboard transition after a single point."""
    need = 2 if best_of == 3 else 3
    if sets1 >= need or sets2 >= need:
        return sets1, sets2, games1, games2, p1_serves, points1, points2

    in_tb = (games1 == 6 and games2 == 6)
    tb_target = (
        10 if (deciding_tb_10 and sets1 == need - 1 and sets2 == need - 1) else 7
    )

    npt1 = points1 + (1 if p1_won_point else 0)
    npt2 = points2 + (0 if p1_won_point else 1)

    if in_tb:
        if npt1 >= tb_target and npt1 - npt2 >= 2:
            # P1 wins tiebreak and set; next set starts 0-0 (serve symmetry holds under wp_neutral)
            return sets1 + 1, sets2, 0, 0, not p1_serves, 0, 0
        if npt2 >= tb_target and npt2 - npt1 >= 2:
            return sets1, sets2 + 1, 0, 0, not p1_serves, 0, 0
        # Tiebreak serve rotation: point 1 served by A, points 2-3 by B, 4-5 by A, ...
        # After point t = npt1 + npt2 is completed, server flips iff t is odd.
        t_played = npt1 + npt2
        next_p1_serves = (not p1_serves) if (t_played % 2 == 1) else p1_serves
        return sets1, sets2, games1, games2, next_p1_serves, npt1, npt2

    # Standard game
    game_won_p1 = npt1 >= 4 and npt1 - npt2 >= 2
    game_won_p2 = npt2 >= 4 and npt2 - npt1 >= 2
    if not (game_won_p1 or game_won_p2):
        # Canonicalize deuce/advantage scores to (3,3), (4,3), (3,4)
        if npt1 >= 3 and npt2 >= 3:
            d = npt1 - npt2
            npt1, npt2 = (3, 3) if d == 0 else ((4, 3) if d > 0 else (3, 4))
        return sets1, sets2, games1, games2, p1_serves, npt1, npt2

    ng1 = games1 + (1 if game_won_p1 else 0)
    ng2 = games2 + (1 if game_won_p2 else 0)
    next_p1_serves = not p1_serves

    if set_is_decided(ng1, ng2):
        if ng1 > ng2:
            return sets1 + 1, sets2, 0, 0, next_p1_serves, 0, 0
        return sets1, sets2 + 1, 0, 0, next_p1_serves, 0, 0

    return sets1, sets2, ng1, ng2, next_p1_serves, 0, 0


def wpa_neutral(
    sets1: int,
    sets2: int,
    games1: int,
    games2: int,
    p1_serves: bool,
    p1_won_point: bool,
    best_of: int = 3,
    points1: int = 0,
    points2: int = 0,
    *,
    tour: str = "atp",
    surface: str | None = None,
    p_srv_avg: float | None = None,
    deciding_tb_10: bool = False,
) -> dict[str, float]:
    """Compute zero-sum neutral Win Probability Added (WPA) for a single point.

    Returns
    -------
    dict
        ``wp_before``: P1 neutral WP before the point.
        ``wp_after``: P1 neutral WP after the point.
        ``wpa_p1``: ``wp_after - wp_before`` (credit to Player 1).
        ``wpa_p2``: ``-wpa_p1`` (exact zero-sum credit to Player 2).
        ``leverage``: ``wp_if_p1_wins - wp_if_p2_wins`` (swing magnitude in [0, 1]).
        ``p_srv_avg``: neutral serve-point probability used.
    """
    s1, s2, g1, g2, bo, pt1, pt2 = _validate_state(
        sets1, sets2, games1, games2, best_of, points1, points2
    )
    p_srv = resolve_neutral_serve_prob(tour=tour, surface=surface, p_srv_avg=p_srv_avg)
    wp_before = wp_neutral(
        s1, s2, g1, g2, bool(p1_serves), bo, pt1, pt2,
        p_srv_avg=p_srv, deciding_tb_10=deciding_tb_10,
    )

    st_win = _advance_point_state(
        s1, s2, g1, g2, bool(p1_serves), True, bo, pt1, pt2, bool(deciding_tb_10)
    )
    st_los = _advance_point_state(
        s1, s2, g1, g2, bool(p1_serves), False, bo, pt1, pt2, bool(deciding_tb_10)
    )
    wp_if_p1 = wp_neutral(
        *st_win[:5], best_of=bo, points1=st_win[5], points2=st_win[6],
        p_srv_avg=p_srv, deciding_tb_10=deciding_tb_10,
    )
    wp_if_p2 = wp_neutral(
        *st_los[:5], best_of=bo, points1=st_los[5], points2=st_los[6],
        p_srv_avg=p_srv, deciding_tb_10=deciding_tb_10,
    )
    wp_after = wp_if_p1 if p1_won_point else wp_if_p2
    delta = wp_after - wp_before
    return {
        "wp_before": wp_before,
        "wp_after": wp_after,
        "wpa_p1": delta,
        "wpa_p2": -delta,
        "leverage": wp_if_p1 - wp_if_p2,
        "p_srv_avg": p_srv,
    }


def wpa_neutral_sequence(
    points: Iterable[dict[str, Any]],
    *,
    best_of: int = 3,
    tour: str = "atp",
    surface: str | None = None,
    p_srv_avg: float | None = None,
    deciding_tb_10: bool = False,
) -> list[dict[str, float]]:
    """Score a chronological sequence of pre-point states + outcomes with neutral WPA.

    Each element of ``points`` must provide ``sets1``, ``sets2``, ``games1``,
    ``games2``, ``p1_serves``, ``p1_won_point``, and optionally ``points1``,
    ``points2`` (default 0; tennis score strings like ``"40"``/``"AD"`` are
    parsed automatically via ``point_count``).
    """
    p_srv = resolve_neutral_serve_prob(tour=tour, surface=surface, p_srv_avg=p_srv_avg)
    out: list[dict[str, float]] = []
    for rec in points:
        g1, g2 = int(rec["games1"]), int(rec["games2"])
        in_tb = (g1 == 6 and g2 == 6)
        raw_pt1 = rec.get("points1", 0)
        raw_pt2 = rec.get("points2", 0)
        pt1 = raw_pt1 if isinstance(raw_pt1, int) else point_count(raw_pt1, in_tiebreak=in_tb)
        pt2 = raw_pt2 if isinstance(raw_pt2, int) else point_count(raw_pt2, in_tiebreak=in_tb)
        out.append(
            wpa_neutral(
                sets1=int(rec["sets1"]),
                sets2=int(rec["sets2"]),
                games1=g1,
                games2=g2,
                p1_serves=bool(rec["p1_serves"]),
                p1_won_point=bool(rec["p1_won_point"]),
                best_of=best_of,
                points1=pt1,
                points2=pt2,
                p_srv_avg=p_srv,
                deciding_tb_10=deciding_tb_10,
            )
        )
    return out


def wp_full(
    p_pre: float,
    sets1: int,
    sets2: int,
    games1: int,
    games2: int,
    p1_serves: bool,
    best_of: int = 3,
    points1: int = 0,
    points2: int = 0,
    *,
    tour: str = "atp",
    surface: str | None = None,
    p_srv_avg: float | None = None,
    p1_served_first: bool | None = None,
    deciding_tb_10: bool = False,
) -> float:
    """Player-aware live win probability companion to ``wp_neutral``.

    Seeds symmetric serve probabilities around the neutral tour/surface base
    so that the opening-state (0-0) win probability reproduces the pre-match
    forecast ``p_pre``, then propagates through the exact live scoreboard
    recursion (``inmatch_seeding.solve_serves`` + ``p_match_from_state``).
    When ``p_pre == 0.5``, reduces identically to ``wp_neutral``.
    """
    from inmatch_seeding import solve_serves, wp as _seeded_wp

    s1, s2, g1, g2, bo, pt1, pt2 = _validate_state(
        sets1, sets2, games1, games2, best_of, points1, points2
    )
    need = 2 if bo == 3 else 3
    if s1 >= need:
        return 1.0
    if s2 >= need:
        return 0.0
    base = resolve_neutral_serve_prob(tour=tour, surface=surface, p_srv_avg=p_srv_avg)
    if abs(float(p_pre) - 0.5) < 1e-12:
        return wp_neutral(
            s1, s2, g1, g2, bool(p1_serves), bo, pt1, pt2,
            p_srv_avg=base, deciding_tb_10=deciding_tb_10,
        )
    p1, p2 = solve_serves(
        float(p_pre), base, bo, p1_served_first, deciding_tb_10=deciding_tb_10
    )
    return float(
        _seeded_wp(
            p1, p2, s1, s2, g1, g2, bool(p1_serves), bo,
            pt1=pt1, pt2=pt2, deciding_tb_10=deciding_tb_10,
        )
    )


__all__ = [
    "TOUR_SERVE_AVG",
    "SURFACE_SERVE_AVG",
    "resolve_neutral_serve_prob",
    "wp_neutral",
    "wpa_neutral",
    "wpa_neutral_sequence",
    "wp_full",
    "parse_game_score",
]
