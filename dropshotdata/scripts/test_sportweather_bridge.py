"""Unit tests for sportweather_bridge.py (cross-language parity with R sportweather)."""
import numpy as np
import pandas as pd

from sportweather_bridge import (
    air_density_index,
    attach_tennis_weather_features,
    lookup_tennis_venue,
    wet_ball_index,
    wind_heat_stress,
)


def test_air_density_and_altitude_carry_parity():
    sl = air_density_index(temp_c=15.0, pressure_hpa=1013.25, rel_humidity=0.0, elevation_m=0.0)
    assert abs(sl["air_density_kgm3"].iloc[0] - 1.225) < 0.005
    assert abs(sl["carry_index"].iloc[0] - 1.00) < 0.005

    hi = air_density_index(temp_c=[20.0, 18.0], rel_humidity=[50.0, 60.0], elevation_m=[655.0, 2640.0])
    assert hi["carry_index"].iloc[0] > 1.08
    assert hi["carry_index"].iloc[1] > 1.32


def test_venue_lookup_and_roof_shielding():
    lu = lookup_tennis_venue(["Mutua Madrid Open", "Bogota", "Paris Masters", "Unknown Open"])
    assert lu["elevation_m"].iloc[0] == 655.0
    assert lu["roof_type"].iloc[0] == "retractable"
    assert lu["elevation_m"].iloc[1] == 2640.0
    assert lu["roof_type"].iloc[2] == "indoor"
    assert lu["roof_type"].iloc[3] == "open"

    wb = wet_ball_index([10.0, 10.0, 10.0], [8.0, 8.0, 8.0], ["open", "indoor", "retractable"])
    assert wb[0] > 0.85
    assert wb[1] == 0.0
    assert wb[2] == 0.0

    wh = wind_heat_stress([32.0, 32.0], [80.0, 80.0], [40.0, 40.0], roof_type=["open", "indoor"])
    assert wh["wind_disruption"].iloc[0] > 0.85
    assert wh["wind_disruption"].iloc[1] == 0.0
    assert wh["heat_stress_c"].iloc[0] > 29.0


def test_attach_tennis_weather_features():
    df = pd.DataFrame({
        "tourney_name": ["Indian Wells", "Mutua Madrid Open", "Bogota", "Paris Masters"],
        "temp_c": [28.0, 22.0, 18.0, 20.0],
        "wind_kmh": [38.0, 38.0, 12.0, 38.0],
        "rain_mm": [0.0, 5.0, 0.0, 0.0],
    })
    out = attach_tennis_weather_features(
        df, tourney_col="tourney_name", temp_col="temp_c", wind_col="wind_kmh", rain_col="rain_mm"
    )
    assert out["sw_carry_index"].iloc[2] > out["sw_carry_index"].iloc[0] + 0.30
    assert out["sw_roof_closed"].iloc[1]  # Madrid closes retractable roof in 5mm rain
    assert out["sw_wind_disruption"].iloc[1] == 0.0
    assert out["sw_wind_disruption"].iloc[3] == 0.0  # Paris Masters indoor
    assert out["sw_wind_disruption"].iloc[0] > 0.75  # Windy Indian Wells open


if __name__ == "__main__":
    test_air_density_and_altitude_carry_parity()
    test_venue_lookup_and_roof_shielding()
    test_attach_tennis_weather_features()
    print("sportweather_bridge.py: ALL TESTS PASSED!")
