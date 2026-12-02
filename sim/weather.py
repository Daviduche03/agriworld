import math
import random

# Abbreviations used in this file:
#   doy  : Day Of Year (1-365)
#   eto  : reference evapotranspiration (mm/day) — the water a well-watered
#          grass would lose; the crop's actual demand is ETo * crop coefficient.


class WeatherSeason:
    def __init__(self, latitude_deg, doy_start, n_days, seed=None, climate_profile="seasonal"):
        self.latitude_deg = latitude_deg
        self.latitude_rad = math.radians(latitude_deg)
        self.doy_start = doy_start
        self.n_days = n_days
        self.climate = climate_profile
        self._rng = random.Random(seed)
        self.days = [self._make_day((doy_start + i - 1) % 365 + 1) for i in range(n_days)]

    def _make_day(self, doy):
        if self.climate == "seasonal":
            t_mean = 22.0 + 12.0 * math.sin((doy - 200) / 365.0 * 2 * math.pi)
        else:
            t_mean = 22.0
        t_amp = 3.0 + 2.0 * math.sin((doy - 100) / 365.0 * 2 * math.pi)
        t_min = t_mean - t_amp
        t_max = t_mean + t_amp

        if self.climate == "seasonal":
            rain = max(0.0, self._rng.gauss(2.0, 3.0))
            if 150 < doy < 260:
                rain *= 0.6
        elif self.climate == "drought":
            # prolonged drought: almost no rain for the whole season
            rain = max(0.0, self._rng.gauss(0.2, 0.4))
        elif self.climate == "intermittent":
            # patches of rain separated by dry stretches
            week = (doy // 7) % 2
            rain = self._rng.gauss(3.0, 1.5) if week == 0 else max(0.0, self._rng.gauss(0.3, 0.4))
        elif self.climate == "heavy_rain":
            # frequent large storms -> high runoff
            rain = max(0.0, self._rng.gauss(8.0, 4.0))
        else:
            rain = max(0.0, self._rng.gauss(1.0, 2.0))

        eto = self._eto_mm(t_min, t_max, doy)
        return {"t_min": t_min, "t_max": t_max, "rain_mm": rain, "eto_mm": eto, "doy": doy}

    def _to_mm(self, t_min, t_max, doy):
        t_mean = (t_min + t_max) / 2.0
        solar_dec = 0.409 * math.sin((2 * math.pi / 365) * doy - 1.39)
        lat = self.latitude_rad
        omega = math.acos(-math.tan(lat) * math.tan(solar_dec))
        dr = 1 + 0.033 * math.cos((2 * math.pi / 365) * doy)
        ra = 24 * 60 / math.pi * 0.0820 * dr * (
            omega * math.sin(lat) * math.sin(solar_dec)
            + math.cos(lat) * math.cos(solar_dec) * math.sin(omega)
        )
        eto = 0.0023 * (t_mean + 17.8) * math.sqrt(max(0.1, max(t_max - t_min, 0.1))) * ra
        return max(0.0, eto)

    def _eto_mm(self, t_min, t_max, doy):
        return self._to_mm(t_min, t_max, doy)