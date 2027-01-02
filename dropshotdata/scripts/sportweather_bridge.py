"""Cross-language Python bridge to the shared `sportweather` v0.2.0 package (C:/dev/sportweather).

Delegates directly to native Python `sportweather` (`import sportweather as sw`) so dropshotverse
inherits the full 314-venue multi-sport registry (31 tennis venues), shared R+Python Parquet cache,
and exact R/Python physics parity (<=3.3e-11) without maintaining duplicated venue tables or formulas.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import sportweather as sw


def sportweather_cache_dir() -> Path:
    """Resolve the shared Parquet cache directory used by R & Python `sportweather`."""
    return sw.cache_dir(create=False)


def lookup_tennis_venue(names: Iterable[str]) -> pd.DataFrame:
    """Resolve tournament or venue names via `sportweather.lookup_venue(..., sport='tennis')`."""
    lu = sw.lookup_venue(list(names), sport="tennis")
    lu["elevation_m"] = pd.to_numeric(lu["elevation_m"], errors="coerce").fillna(0.0)
    lu["roof_type"] = lu["roof_type"].fillna("open")
    return lu[["input_venue", "venue", "country", "lat", "lon", "elevation_m", "roof_type"]]


def is_roof_closed(roof_type, rain_mm=0.0, close_threshold_mm: float = 0.5) -> np.ndarray:
    """Delegate to `sportweather.is_roof_closed()` (always returning an ndarray for vectorized callers)."""
    res = sw.is_roof_closed(roof_type, rain_mm=rain_mm, close_threshold_mm=close_threshold_mm)
    return np.atleast_1d(np.asarray(res, dtype=bool))


def air_density_index(temp_c, pressure_hpa=np.nan, rel_humidity=50.0, elevation_m=0.0) -> pd.DataFrame:
    """Delegate to `sportweather.air_density_index()`."""
    return sw.air_density_index(
        temp_c=temp_c,
        pressure_hpa=pressure_hpa,
        rel_humidity=rel_humidity,
        elevation_m=elevation_m,
    )


def wet_ball_index(pre_rain_6h_mm, match_rain_mm, roof_type="open", close_threshold_mm: float = 0.5) -> np.ndarray:
    """Delegate to `sportweather.wet_ball_index()`."""
    return np.atleast_1d(
        np.asarray(
            sw.wet_ball_index(
                pre_rain_6h_mm=pre_rain_6h_mm,
                match_rain_mm=match_rain_mm,
                roof_type=roof_type,
                close_threshold_mm=close_threshold_mm,
            ),
            dtype=float,
        )
    )


def wind_heat_stress(temp_c, rel_humidity=50.0, wind_kmh=0.0, wind_gust_kmh=np.nan, roof_type="open") -> pd.DataFrame:
    """Delegate to `sportweather.wind_heat_stress()`."""
    return sw.wind_heat_stress(
        temp_c=temp_c,
        rel_humidity=rel_humidity,
        wind_kmh=wind_kmh,
        wind_gust_kmh=wind_gust_kmh,
        roof_type=roof_type,
    )


def load_cached_daily(cache_dir: Path | None = None) -> pd.DataFrame:
    """Load all cached daily Parquet files produced by R/Python `sportweather`."""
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
