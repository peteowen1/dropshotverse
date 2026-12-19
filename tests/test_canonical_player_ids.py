"""Regression tests for Issue #45: canonical player IDs across bridge, draw, and ratings."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "dropshotdata" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bridge_tennismylife as bridge  # noqa: E402
import fetch_wta_upcoming as fwu  # noqa: E402
import usopen_live_draw as uld  # noqa: E402


def _seed_mini_archive(tmp_path: Path, monkeypatch) -> None:
    """Create a minimal Sackmann archive in tmp_path and clear bridge caches."""
    monkeypatch.setattr(bridge, "DD", tmp_path)
    bridge._ARCHIVE_NAMES_CACHE.clear()
    bridge._NAME_TO_ID_CACHE.clear()
    bridge._LOOSE_NAME_TO_ID_CACHE.clear()

    def write_csv(tour: str, suffix: str, year: int, rows: list[tuple]):
        d = tmp_path / "raw" / "github" / tour
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            rows, columns=["winner_id", "winner_name", "loser_id", "loser_name"]
        ).to_csv(d / f"{tour}_matches{suffix}_{year}.csv", index=False)

    write_csv(
        "wta",
        "",
        2025,
        [
            (213873, "Gabriela Andrea Knutson", 211817, "Elena Gabriela Ruse"),
            (216133, "Xin Yu Wang", 214544, "Aryna Sabalenka"),
            (215613, "Xiyu Wang", 210886, "Mayar Sherif"),
            (900001, "Ann Beth Lee", 900002, "Ann Marie Lee"),
            (222506, "Anastasiya Soboleva", 203297, "Nadiya Kichenok"),
        ],
    )
    write_csv(
        "wta",
        "_qual_itf",
        2025,
        [
            (223087, "Tara Wurth", 222297, "Maria Kozyreva"),
        ],
    )
    write_csv(
        "atp",
        "",
        2025,
        [
            (207352, "Bu Yunchaokete", 200670, "J. J. Wolf"),
            (207686, "Alexander Shevchenko", 209406, "Abedallah Shelbayh"),
            (214165, "Joao Pedro Didoni Bonini", 200748, "Andres Andrade"),
        ],
    )
    # Historical homonym from 2001 should not make an active 2025 loose key ambiguous.
    write_csv("wta", "", 2001, [(500001, "Gabriela Old Knutson", 500002, "Old Opponent")])


def test_canonical_ids_consistent_across_bridge_and_wta_upcoming(tmp_path, monkeypatch):
    _seed_mini_archive(tmp_path, monkeypatch)

    # Bridge canonical resolver
    assert bridge.resolve_player_uid("Gabriela Knutson", "wta") == "wta:213873"
    assert bridge.resolve_player_uid("Yunchaokete Bu", "atp") == "atp:207352"
    assert bridge.resolve_player_uid("Elena-Gabriela Ruse", "wta") == "wta:211817"
    assert bridge.resolve_player_uid("J.J. Wolf", "atp") == "atp:200670"
    assert bridge.resolve_player_uid("Xinyu Wang", "wta") == "wta:216133"
    assert bridge.resolve_player_uid("Wang Xinyu", "wta") == "wta:216133"
    assert bridge.resolve_player_uid("Xiyu Wang", "wta") == "wta:215613"
    assert bridge.resolve_player_uid("Aleksandr Shevchenko", "atp") == "atp:207686"
    assert bridge.resolve_player_uid("Abdullah Shelbayh", "atp") == "atp:209406"
    assert bridge.resolve_player_uid("Mayar Sherif Ahmed Abdelaziz", "wta") == "wta:210886"
    assert bridge.resolve_player_uid("Anastasiia Sobolieva", "wta") == "wta:222506"
    assert bridge.resolve_player_uid("Tara Wuerth", "wta") == "wta:223087"
    assert bridge.resolve_player_uid("JoÃƒÂ£o Pedro Didoni Bonini", "atp") == "atp:214165"
    # Ambiguous key must still return None rather than guessing
    assert bridge.resolve_player_uid("Ann Lee", "wta") is None

    # fetch_wta_upcoming uses the exact same canonical resolver (including qual_itf)
    m, loose = fwu.build_name_to_uid()
    assert fwu.resolve_wta_name("Gabriela Knutson", m, loose) == "wta:213873"
    assert fwu.resolve_wta_name("XINYU WANG", m, loose) == "wta:216133"
    assert fwu.resolve_wta_name("Wang Xinyu", m, loose) == "wta:216133"
    assert fwu.resolve_wta_name("Xiyu Wang", m, loose) == "wta:215613"
    assert fwu.resolve_wta_name("Tara Wuerth", m, loose) == "wta:223087"
    assert fwu.resolve_wta_name("Mayar Sherif Ahmed Abdelaziz", m, loose) == "wta:210886"

    # Synthetic/NEW_ IDs canonicalize back to real archive IDs
    assert bridge.canonicalize_uid("wta:974099997", "Gabriela Knutson", "wta") == "wta:213873"
    assert bridge.canonicalize_uid("wta:NEW_Gabriela_Knutson", "Gabriela Knutson", "wta") == "wta:213873"
    assert bridge.canonicalize_uid("atp:NEW_Yunchaokete_Bu", "Yunchaokete Bu", "atp") == "atp:207352"
    # Real archive IDs are never overwritten
    assert bridge.canonicalize_uid("wta:213873", "Gabriela Knutson", "wta") == "wta:213873"


def test_live_draw_prefers_real_archive_uid_over_newer_synthetic_uid():
    """A newer synthetic 9e8+ TML row must NEVER shadow a real archive uid."""
    df = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2001-05-01"),
                "winner_uid": "wta:500001",
                "winner_name": "Gabriela Old Knutson",
                "loser_uid": "wta:500002",
                "loser_name": "Old Opponent",
            },
            {
                "date": pd.Timestamp("2025-08-01"),
                "winner_uid": "wta:213873",
                "winner_name": "Gabriela Andrea Knutson",
                "loser_uid": "atp:207352",
                "loser_name": "Bu Yunchaokete",
            },
            {
                "date": pd.Timestamp("2025-09-01"),
                "winner_uid": "atp:207686",
                "winner_name": "Alexander Shevchenko",
                "loser_uid": "wta:216133",
                "loser_name": "Xin Yu Wang",
            },
            # Simulate a stale synthetic 9e8+ row arriving on a NEWER date
            {
                "date": pd.Timestamp("2026-08-25"),
                "winner_uid": "wta:974099997",
                "winner_name": "Gabriela Knutson",
                "loser_uid": "wta:921714662",
                "loser_name": "Xinyu Wang",
            },
        ]
    )
    n2u = uld.build_name_to_uid(df)
    assert uld.lookup_uid(n2u, "Gabriela Knutson") == "wta:213873"
    assert uld.lookup_uid(n2u, "Xinyu Wang") == "wta:216133"
    assert uld.lookup_uid(n2u, "Wang Xinyu") == "wta:216133"
    assert uld.lookup_uid(n2u, "Yunchaokete Bu") == "atp:207352"
    assert uld.lookup_uid(n2u, "Aleksandr Shevchenko") == "atp:207686"


def test_build_blog_data_canonicalizes_stale_live_and_locked_ids(tmp_path, monkeypatch):
    """draw_uids_by_tour maps stale synthetic/NEW_ ids in draw files to canonical archive ids."""
    _seed_mini_archive(tmp_path, monkeypatch)
    import build_blog_data as bbd

    locked = tmp_path / "locked.json"
    locked.write_text(
        json.dumps(
            {
                "atp": {
                    "probs": {"atp:NEW_Yunchaokete_Bu": {}},
                    "names": {"atp:NEW_Yunchaokete_Bu": "Yunchaokete Bu"},
                },
                "wta": {
                    "probs": {"wta:214544": {}},
                    "names": {"wta:214544": "Aryna Sabalenka"},
                },
            }
        ),
        encoding="utf-8",
    )
    live = tmp_path / "live.parquet"
    pd.DataFrame(
        [
            {"tour": "wta", "player_id": "wta:974099997", "player_name": "Gabriela Knutson"},
            {"tour": "wta", "player_id": "wta:921714662", "player_name": "Xinyu Wang"},
            {"tour": "atp", "player_id": "atp:902641161", "player_name": "Aleksandr Shevchenko"},
        ]
    ).to_parquet(live, index=False)

    monkeypatch.setattr(bbd, "PREDICTIONS_JSON", locked)
    got = bbd.draw_uids_by_tour(live_path=live, upcoming_path=tmp_path / "absent.parquet")
    assert got["atp"] == {"atp:207352", "atp:207686"}
    assert got["wta"] == {"wta:214544", "wta:213873", "wta:216133"}
