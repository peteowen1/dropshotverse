"""Do the Hawk-Eye-derived fields in the captured Slam point tapes ever populate?

Ticket 16 left this open: ServeWidth / ServeDepth / ReturnDepth / KickHeight /
P1DistanceRun / P2DistanceRun were empty on a doubles sample and nobody checked
singles. Issue #42 (ball-tracking shot metrics) needs the answer. Read-only: it
reads the newest history.*.json per match under raw/<slam>/<year>/ and prints,
per field, how many points carry a non-empty, non-zero value, split by
singles/doubles. Nothing is fetched and nothing is written.

    python check_hawkeye_fields.py [slam] [year]      (default: usopen 2026)

Singles is judged from the match-id prefix (MS/WS = singles, the capturer's
draw codes) - ASSUMED, not verified against a real match id; anything else is
reported as "other". Check the first lines of output against a known match.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _common  # noqa: E402

FIELDS = ["ServeWidth", "ServeDepth", "ReturnDepth", "KickHeight",
          "P1DistanceRun", "P2DistanceRun", "Speed_MPH", "RallyCount"]


def populated(v) -> bool:
    """Non-empty and not a zero; the empty doubles sample used '' and 0."""
    if v is None:
        return False
    s = str(v).strip()
    if s == "":
        return False
    try:
        return float(s) != 0.0
    except ValueError:
        return True


def newest(files: list[Path]) -> Path | None:
    # content-addressed names are history.<epoch>.<sha>.json; epoch sorts numerically
    def key(p: Path) -> int:
        try:
            return int(p.name.split(".")[1])
        except (IndexError, ValueError):
            return -1
    return max(files, key=key) if files else None


def scan(root: Path) -> dict:
    """{group: {"matches": n, "points": n, field: n_populated}} for one tape root."""
    out: dict = defaultdict(lambda: defaultdict(int))
    for md in sorted(p for p in root.iterdir() if p.is_dir()):
        f = newest(list(md.glob("history.*.json")))
        if f is None:
            continue
        pts = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(pts, list):
            continue
        # the capturer's tapes include non-point rows; count real points only
        pts = [p for p in pts if str(p.get("PointNumber", "")).isdigit()]
        group = "singles" if md.name[:2].upper() in ("MS", "WS") else "other"
        g = out[group]
        g["matches"] += 1
        g["points"] += len(pts)
        for fld in FIELDS:
            g[fld] += sum(populated(p.get(fld)) for p in pts)
    return out


def main() -> None:
    slam = sys.argv[1] if len(sys.argv) > 1 else "usopen"
    year = sys.argv[2] if len(sys.argv) > 2 else "2026"
    root = _common.RAW / slam / year
    if not root.is_dir():
        sys.exit(f"no capture at {root}")
    res = scan(root)
    if not res:
        sys.exit(f"no history tapes under {root}")
    for group, g in sorted(res.items()):
        print(f"\n{group}: {g['matches']} matches, {g['points']} points")
        for fld in FIELDS:
            n = g[fld]
            print(f"  {fld:<14} {n:>8} populated  ({n / max(g['points'], 1):6.1%})")


if __name__ == "__main__":
    main()
