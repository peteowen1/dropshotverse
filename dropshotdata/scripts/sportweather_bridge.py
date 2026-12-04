"""Cross-language Python bridge to the shared `sportweather` package (C:/dev/sportweather).

Provides exact numerical parity with `sportweather` R physics functions:
  - `lookup_tennis_venue()` — coordinates, elevation_m, and roof_type (`open`, `retractable`, `indoor`)
  - `air_density_index()` — moist-air density rho (kg/m^3) and aerodynamic carry_index (`1.225 / rho`)
  - `wind_heat_stress()` — roof-aware wind_disruption `[0, 1]` and Stull/WBGT shade heat_stress_c
  - `wet_ball_index()` — roof-aware rain/wet-surface severity `[0, 1]`
  - `load_cached_daily()` / `load_cached_hourly()` — reads Parquet files written by `sportweather`
  - `attach_tennis_weather_features()` — vectorized match-level enrichment for tennis DataFrames
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Canonical tennis venue registry synced with C:/dev/sportweather/R/venues.R
TENNIS_VENUES: list[dict] = [
    {"venue": "Melbourne Park", "aliases": ("australian open", "melbourne"), "country": "AU", "lat": -37.8216, "lon": 144.9785, "elevation_m": 12.0, "roof_type": "retractable"},
    {"venue": "Roland Garros", "aliases": ("french open", "roland-garros"), "country": "FR", "lat": 48.8470, "lon": 2.2492, "elevation_m": 35.0, "roof_type": "retractable"},
    {"venue": "Wimbledon", "aliases": ("all england club",), "country": "GB", "lat": 51.4343, "lon": -0.2145, "elevation_m": 30.0, "roof_type": "retractable"},
    {"venue": "Flushing Meadows", "aliases": ("us open", "new york"), "country": "US", "lat": 40.7498, "lon": -73.8470, "elevation_m": 8.0, "roof_type": "retractable"},
    {"venue": "Caja Magica", "aliases": ("madrid", "mutua madrid open", "madrid masters"), "country": "ES", "lat": 40.3690, "lon": -3.6844, "elevation_m": 655.0, "roof_type": "retractable"},
    {"venue": "Indian Wells Tennis Garden", "aliases": ("indian wells", "bnp paribas open"), "country": "US", "lat": 33.7240, "lon": -116.3056, "elevation_m": 34.0, "roof_type": "open"},
    {"venue": "Roy Emerson Arena", "aliases": ("gstaad", "swiss open gstaad"), "country": "CH", "lat": 46.4727, "lon": 7.2869, "elevation_m": 1050.0, "roof_type": "open"},
    {"venue": "Kitzbuhel", "aliases": ("generali open", "kitzbuehel"), "country": "AT", "lat": 47.4464, "lon": 12.3921, "elevation_m": 762.0, "roof_type": "open"},
    {"venue": "Bogota", "aliases": ("copa colsanitas", "country club de bogota"), "country": "CO", "lat": 4.7110, "lon": -74.0721, "elevation_m": 2640.0, "roof_type": "open"},
    {"venue": "Guadalajara", "aliases": ("guadalajara open",), "country": "MX", "lat": 20.6597, "lon": -103.3496, "elevation_m": 1566.0, "roof_type": "open"},
    {"venue": "Mexico City", "aliases": ("mexico city open", "cdmx"), "country": "MX", "lat": 19.4326, "lon": -99.1332, "elevation_m": 2240.0, "roof_type": "open"},
    {"venue": "Munich", "aliases": ("bmw open",), "country": "DE", "lat": 48.1351, "lon": 11.5820, "elevation_m": 519.0, "roof_type": "open"},
    {"venue": "Geneva", "aliases": ("geneva open",), "country": "CH", "lat": 46.2044, "lon": 6.1432, "elevation_m": 375.0, "roof_type": "open"},
    {"venue": "Paris Bercy", "aliases": ("paris masters", "rolex paris masters", "accor arena"), "country": "FR", "lat": 48.8386, "lon": 2.3785, "elevation_m": 38.0, "roof_type": "indoor"},
    {"venue": "Pala Alpitour", "aliases": ("atp finals", "turin", "inalpi arena"), "country": "IT", "lat": 45.0419, "lon": 7.6522, "elevation_m": 239.0, "roof_type": "indoor"},
]


def sportweather_cache_dir() -> Path:
    """Resolve the shared Parquet cache directory used by R `sportweather::sw_cache_dir()`."""
    env_dir = os.environ.get("SPORTWEATHER_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "R" / "cache" / "R" / "sportweather" / "parquet"
    return Path.home() / ".cache" / "R" / "sportweather" / "parquet"


def lookup_tennis_venue(names: Iterable[str]) -> pd.DataFrame:
    """Resolve tournament or venue names to coordinates, elevation_m, and roof_type."""
    lut: list[tuple[str, dict]] = []
    for row in TENNIS_VENUES:
        keys = [row["venue"].lower(), *row["aliases"]]
        for k in keys:
            lut.append((k, row))
    # Longer keys first so substring fallback prefers exact tournament names
    lut.sort(key=lambda kv: -len(kv[0]))

    out_rows = []
    for raw in names:
        s = "" if pd.isna(raw) else str(raw).strip().lower()
        hit = None
        if s:
            for k, row in lut:
                if s == k:
                    hit = row
                    break
            if hit is None:
                for k, row in lut:
                    if k in s:
                        hit = row
                        break
        if hit is not None:
            out_rows.append({
                "input_venue": raw,
                "venue": hit["venue"],
                "country": hit["country"],
                "lat": hit["lat"],
                "lon": hit["lon"],
                "elevation_m": hit["elevation_m"],
                "roof_type": hit["roof_type"],
            })
        else:
            out_rows.append({
                "input_venue": raw,
                "venue": None,
                "country": None,
                "lat": np.nan,
                "lon": np.nan,
                "elevation_m": 0.0,
                "roof_type": "open",
            })
    return pd.DataFrame(out_rows)


def is_roof_closed(roof_type, rain_mm=0.0, close_threshold_mm: float = 0.5) -> np.ndarray:
    """Match `sportweather::sw_is_roof_closed()`."""
    rt = np.atleast_1d(np.asarray(roof_type, dtype=object))
    rn = np.atleast_1d(np.asarray(rain_mm, dtype=float))
    rt, rn = np.broadcast_arrays(rt, rn)
    rt_low = np.array([str(x).strip().lower() if x is not None and not (isinstance(x, float) and np.isnan(x)) else "open" for x in rt.ravel()]).reshape(rt.shape)
    rn_clean = np.where(np.isfinite(rn), rn, 0.0)
    return (rt_low == "indoor") | ((rt_low == "retractable") & (rn_clean >= close_threshold_mm))


def air_density_index(temp_c, pressure_hpa=np.nan, rel_humidity=50.0, elevation_m=0.0) -> pd.DataFrame:
    """Exact numerical match to `sportweather::sw_air_density_index()`."""
    tc, pr, rh, el = np.broadcast_arrays(
        np.atleast_1d(np.asarray(temp_c, dtype=float)),
        np.atleast_1d(np.asarray(pressure_hpa, dtype=float)),
        np.atleast_1d(np.asarray(rel_humidity, dtype=float)),
        np.atleast_1d(np.asarray(elevation_m, dtype=float)),
    )
    el = np.where(np.isfinite(el), np.maximum(0.0, el), 0.0)
    rh = np.clip(np.where(np.isfinite(rh), rh, 50.0), 0.0, 100.0)
    pr_est = 1013.25 * (1.0 - 2.25577e-5 * el) ** 5.25588
    p_hpa = np.where(np.isfinite(pr) & (pr > 500.0), pr, pr_est)

    es = 6.1078 * np.exp((17.27 * tc) / (tc + 237.3))
    pv = (rh / 100.0) * es * 100.0
    pd_pa = np.maximum(1000.0, p_hpa * 100.0 - pv)
    tk = tc + 273.15
    rho = np.where(np.isfinite(tc), (pd_pa / (287.058 * tk)) + (pv / (461.495 * tk)), np.nan)
    return pd.DataFrame({"air_density_kgm3": rho, "carry_index": 1.225 / rho})


def wet_ball_index(pre_rain_6h_mm, match_rain_mm, roof_type="open", close_threshold_mm: float = 0.5) -> np.ndarray:
    """Exact numerical match to `sportweather::sw_wet_ball_index()`."""
    pre, mat, rt = np.broadcast_arrays(
        np.atleast_1d(np.asarray(pre_rain_6h_mm, dtype=float)),
        np.atleast_1d(np.asarray(match_rain_mm, dtype=float)),
        np.atleast_1d(np.asarray(roof_type, dtype=object)),
    )
    pre = np.maximum(0.0, np.where(np.isfinite(pre), pre, 0.0))
    mat = np.maximum(0.0, np.where(np.isfinite(mat), mat, 0.0))
    closed = is_roof_closed(rt, mat, close_threshold_mm=close_threshold_mm)
    eff_mm = np.where(closed, 0.0, mat + 0.40 * pre)
    return 1.0 - np.exp(-eff_mm / 4.0)


def wind_heat_stress(temp_c, rel_humidity=50.0, wind_kmh=0.0, wind_gust_kmh=np.nan, roof_type="open") -> pd.DataFrame:
    """Exact numerical match to `sportweather::sw_wind_heat_stress()`."""
    tc, rh, ws, wg, rt = np.broadcast_arrays(
        np.atleast_1d(np.asarray(temp_c, dtype=float)),
        np.atleast_1d(np.asarray(rel_humidity, dtype=float)),
        np.atleast_1d(np.asarray(wind_kmh, dtype=float)),
        np.atleast_1d(np.asarray(wind_gust_kmh, dtype=float)),
        np.atleast_1d(np.asarray(roof_type, dtype=object)),
    )
    rh = np.clip(np.where(np.isfinite(rh), rh, 50.0), 5.0, 100.0)
    ws = np.maximum(0.0, np.where(np.isfinite(ws), ws, 0.0))
    wg = np.where(np.isfinite(wg), np.maximum(ws, wg), 1.4 * ws)
    rt_low = np.array([str(x).strip().lower() if x is not None and not (isinstance(x, float) and np.isnan(x)) else "open" for x in rt.ravel()]).reshape(rt.shape)

    eff_wind = np.where(rt_low == "indoor", 0.0, 0.55 * ws + 0.45 * wg)
    wind_dis = np.where(rt_low == "indoor", 0.0, 1.0 / (1.0 + np.exp(-(eff_wind - 28.0) / 8.0)))

    tw = (
        tc * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(tc + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    wbgt_proxy = 0.7 * tw + 0.3 * tc
    return pd.DataFrame({"wind_disruption": wind_dis, "heat_stress_c": wbgt_proxy})


def load_cached_daily(cache_dir: Path | None = None) -> pd.DataFrame:
    """Load all cached daily Parquet files produced by R `sportweather::sw_fetch_daily()`."""
    d = Path(cache_dir) if cache_dir is not None else sportweather_cache_dir()
    if not d.exists():
        return pd.DataFrame()
    files = sorted(p for p in d.glob("*.parquet") if not p.name.startswith("hourly_"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def attach_tennis_weather_features(
    df: pd.DataFrame,
    tourney_col: str = "tourney_name",
    temp_col: str | None = None,
    humidity_col: str | None = None,
    wind_col: str | None = None,
    rain_col: str | None = None,
    indoor_col: str | None = None,
) -> pd.DataFrame:
    """Attach venue elevation, roof status, aerodynamic carry_index, wind_disruption, and heat_stress_c."""
    out = df.copy()
    n = len(out)
    if n == 0:
        return out

    names = out[tourney_col].tolist() if tourney_col in out.columns else [None] * n
    vmeta = lookup_tennis_venue(names)
    roof = vmeta["roof_type"].to_numpy(dtype=object)
    if indoor_col and indoor_col in out.columns:
        is_ind = out[indoor_col].fillna(False).astype(bool).to_numpy()
        roof = np.where(is_ind, "indoor", roof)

    temp = out[temp_col].to_numpy(dtype=float) if (temp_col and temp_col in out.columns) else np.full(n, 22.0)
    rh = out[humidity_col].to_numpy(dtype=float) if (humidity_col and humidity_col in out.columns) else np.full(n, 50.0)
    wind = out[wind_col].to_numpy(dtype=float) if (wind_col and wind_col in out.columns) else np.full(n, 10.0)
    rain = out[rain_col].to_numpy(dtype=float) if (rain_col and rain_col in out.columns) else np.full(n, 0.0)

    closed = is_roof_closed(roof, rain)
    eff_roof = np.where(closed, "indoor", roof)
    air = air_density_index(temp_c=temp, rel_humidity=rh, elevation_m=vmeta["elevation_m"].to_numpy(dtype=float))
    wh = wind_heat_stress(temp_c=temp, rel_humidity=rh, wind_kmh=wind, roof_type=eff_roof)

    out["sw_elevation_m"] = vmeta["elevation_m"].to_numpy(dtype=float)
    out["sw_roof_closed"] = closed
    out["sw_carry_index"] = air["carry_index"].to_numpy(dtype=float)
    out["sw_wind_disruption"] = wh["wind_disruption"].to_numpy(dtype=float)
    out["sw_heat_stress_c"] = wh["heat_stress_c"].to_numpy(dtype=float)
    return out
