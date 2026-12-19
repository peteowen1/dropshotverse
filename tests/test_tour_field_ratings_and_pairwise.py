"""Regression tests for Issue #43: whole-tour field ratings, official_id, and per-event pairwise."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import event_tables as et  # noqa: E402
import fetch_wta_upcoming as fwu  # noqa: E402


def test_event_tables_field_by_tour_and_official_id_map():
    df = pd.DataFrame(
        [
            {"tour": "WTA", "player_id": "wta:214544", "official_id": "320760"},
            {"tour": "wta", "player_id": "wta:NEW_Debut_Player", "official_id": 399999.0},
            {"tour": "atp", "player_id": "atp:206173", "official_id": None},
        ]
    )
    assert et.field_by_tour(df) == {
        "wta": {"wta:214544", "wta:NEW_Debut_Player"},
        "atp": {"atp:206173"},
    }
    assert et.official_id_map(df) == {
        "wta:214544": "320760",
        "wta:NEW_Debut_Player": "399999",
    }
    assert et.field_by_tour(df.iloc[:0]) == {}
    assert et.official_id_map(df.drop(columns=["official_id"])) == {}


def test_format_official_id():
    assert fwu.format_official_id(324166) == "324166"
    assert fwu.format_official_id(324166.0) == "324166"
    assert fwu.format_official_id(" 320760 ") == "320760"
    assert fwu.format_official_id(None) is None
    assert fwu.format_official_id(float("nan")) is None


def test_build_active_pool_admits_zero_history_draw_players_and_anchors_enforce_coverage(tmp_path):
    import build_blog_data as bbd

    as_of = pd.Timestamp("2026-10-01")
    bridged_df = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2026-09-10"),
                "tour": "wta",
                "level_file": "tour",
                "winner_uid": "wta:1",
                "loser_uid": "wta:2",
                "winner_name": "Player One",
                "loser_name": "Player Two",
            }
        ]
    )
    pool = bbd.build_active_pool(
        bridged_df,
        "wta",
        as_of,
        elo_path=str(tmp_path / "unused.parquet"),
        top_n=150,
        must_include={"wta:1", "wta:NEW_Unseen_Wildcard"},
        include_zero_history=True,
    )
    assert "wta:NEW_Unseen_Wildcard" in pool
    assert bbd.build_match_counts(bridged_df, as_of).get("wta:NEW_Unseen_Wildcard", 0) == 0

    # Anchors must reject a ratings table missing a required draw player
    rows = []
    for tour in ("atp", "wta"):
        for i in range(110):
            rows.append(
                {
                    "player_id": f"{tour}:{i}",
                    "tour": tour,
                    "elo_overall": 2300.0 - i * 5.0,
                    "bt_rating": 2.0 - i * 0.03,
                }
            )
    ratings = pd.DataFrame(rows)
    bbd.check_ratings_anchors(ratings, as_of, required_uids={"wta": {"wta:0", "wta:1"}})
    with pytest.raises(SystemExit):
        bbd.check_ratings_anchors(
            ratings,
            as_of,
            required_uids={"wta": {"wta:0", "wta:NEW_Missing_From_Table"}},
        )


def test_simulate_event_field_file_supports_atp_and_publishes_official_id_and_pairwise(tmp_path):
    """Generic --field-file path works for ATP/WTA tour events and writes full pairwise odds."""
    import simulate_wta_event as swe

    entrants = [
        {"name": "Alpha Player", "uid": "atp:101", "seed": "1", "official_id": "A101"},
        {"name": "Beta Player", "uid": "atp:102", "seed": "2", "official_id": "A102"},
        {"name": "Gamma Player", "uid": "atp:103", "official_id": "A103"},
        {"name": "Delta Wildcard", "uid": None, "official_id": "A104"},
    ]
    field_file = tmp_path / "atp_field.json"
    field_file.write_text(json.dumps(entrants), encoding="utf-8")

    out_pred = tmp_path / "upcoming_predictions.parquet"
    out_draw = tmp_path / "upcoming_draw.json"
    out_pw = tmp_path / "upcoming_pairwise.parquet"

    hist = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-10-01")],
            "winner_uid": ["atp:101"],
            "winner_name": ["Alpha Player"],
            "loser_uid": ["atp:102"],
            "loser_name": ["Beta Player"],
        }
    )

    def fake_matrices(uids, ptab, tour, surface, best_of, level, h2h, date0, cat_levels, models, rounds, **kwargs):
        n = len(uids)
        M = np.full((n, n), 0.5)
        # Make seed 1 (atp:101) clearly strongest so top-seed anchor passes
        idx_top = uids.index("atp:101")
        for j in range(n):
            if j != idx_top:
                M[idx_top, j] = 0.90
                M[j, idx_top] = 0.10
        np.fill_diagonal(M, np.nan)
        return {st: M.copy() for st in rounds}

    argv = [
        "simulate_wta_event.py",
        "--field-file",
        str(field_file),
        "--tour",
        "atp",
        "--tournament-id",
        "2026-shanghai",
        "--tournament-name",
        "Shanghai Masters",
        "--surface",
        "Hard",
        "--level",
        "M",
        "--draw-size",
        "4",
        "--start-date",
        "2026-11-05",
        "--as-of",
        "2026-10-25",
        "--allow-partial",
        "--no-merge",
        "--sims",
        "50",
        "--out",
        str(out_pred),
        "--out-draw",
        str(out_draw),
        "--out-pairwise",
        str(out_pw),
    ]

    with mock.patch.multiple(
        swe,
        train_bagged_model=lambda: (None, None, None),
        load_age_table=lambda: None,
        bridge=SimpleNamespace(
            load_matches_with_bridge=lambda hm: None,
            build_name_to_id=lambda tour: {},
            build_loose_name_to_id=lambda tour: {},
            resolve_player_uid=lambda *a, **k: None,
            canonicalize_uid=lambda uid, *a, **k: uid,
        ),
        hm=SimpleNamespace(prepare=lambda _: (hist, None)),
        stu=SimpleNamespace(build_snapshots=lambda *a, **k: {}),
        build_h2h_dict=lambda uids: {},
        build_player_table=lambda *a, **k: {},
        build_round_pred_matrices=fake_matrices,
    ), mock.patch.object(sys, "argv", argv):
        swe.main()

    preds = pd.read_parquet(out_pred)
    assert len(preds) == 4
    assert set(preds["tour"]) == {"atp"}
    assert set(preds["tournament_id"]) == {"2026-shanghai"}
    assert "official_id" in preds.columns
    oid_map = et.official_id_map(preds)
    assert oid_map["atp:101"] == "A101"
    assert oid_map["atp:NEW_Delta_Wildcard"] == "A104"

    pw = pd.read_parquet(out_pw)
    # 4-player draw has 2 rounds (SF, F) x (4 * 3) ordered pairs = 24 rows
    assert len(pw) == 2 * 4 * 3
    assert set(pw["round"]) == {"SF", "F"}
    assert set(pw["tournament_id"]) == {"2026-shanghai"}
    assert set(pw["tour"]) == {"atp"}
    assert set(pw["player_id_a"]) == set(preds["player_id"])
