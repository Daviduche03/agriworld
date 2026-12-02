import math
from dataclasses import dataclass

from sim.models import Field, Zone
from sim.weather import WeatherSeason


@dataclass
class ZoneState:
    """The computed state of one field zone on one day.

    Abbreviation reference:
      doy : Day Of Year (1-365).
      dap : Days After Planting (1 = planting day).
      gdd : Growing Degree Days — cumulative heat the crop has received.
      stage / stage_frac : growth stage (emergence/vegetative/flowering/
            grain_fill/ripening) and how far through that stage it is (0-1).
      swc_frac : soil water content as a fraction — measured from wilting
            point (wp) up to field capacity (fc). 0 = at wp (bone dry),
            1 = at fc (full). So this is the "usable water remaining" fraction.
      depletion_mm : how much water the crop has used up from the soil, in mm.
      raw_mm    : Readily Available Water — the water the crop can use before
            it starts to get stressed. Below this, stress rises.
      taw_mm    : Total Available Water — all the water the soil can hold for
            the crop (from wilting point to field capacity).
      kc        : crop coefficient (FAO-56) — converts ETo to crop demand.
      et_actual / et_potential_mm : water the crop actually used vs. would use
            if it had unlimited water, that day (mm). et = evapotranspiration.
      stress_factor : 0 = no stress, 1 = fully stressed. Drives yield loss.
      leaf_area_index : how much leaf surface per ground area (drives growth).
      biomass_kg_ha  : total dry plant material grown so far (kg per hectare).
      cum_def_veg/flower/grain/rip : cumulative water-stress deficit accrued
            during each growth stage (used to compute final yield loss).
      n_veg/flower/grain/rip : number of days spent in each stage.
      rain_used / irrigation_used_mm : water received from rain / irrigation
            that actually soaked in that day.
      runoff_mm / percolation_mm : water lost to surface runoff / drained
            below the root zone that day.
    """
    zone: Zone
    doy: int
    dap: int
    gdd: float
    stage: str
    stage_frac: float
    swc_frac: float
    depletion_mm: float
    raw_mm: float
    taw_mm: float
    root_depth_m: float
    kc: float
    et_actual_mm: float
    et_potential_mm: float
    stress_factor: float
    leaf_area_index: float
    biomass_kg_ha: float
    cum_def_veg: float
    cum_def_flower: float
    cum_def_grain: float
    cum_def_rip: float
    n_veg: int
    n_flower: int
    n_grain: int
    n_rip: int
    rain_used_mm: float
    irrigation_used_mm: float
    runoff_mm: float
    percolation_mm: float


class Simulator:
    """Runs the physics that turn weather + irrigation actions into crop/soil state.

    Each `simulate` call advances a whole season day-by-day. The abbreviations in
    the helper methods below follow the same meanings as in models.py / ZoneState.
    """

    def __init__(self, field: Field, weather: WeatherSeason):
        self.field = field
        self.weather = weather

    def _stage_for_gdd(self, crop, gdd):
        """Map cumulative heat (gdd) to a growth stage and how far through it."""
        em = crop.gdd_emergence
        sil = crop.gdd_silking
        mat = crop.gdd_maturity
        if gdd < em:
            return "emergence", max(0.0, gdd / em)
        if gdd < sil:
            return "vegetative", (gdd - em) / (sil - em)
        if gdd < sil + 0.25 * (mat - sil):
            return "flowering", (gdd - sil) / (0.25 * (mat - sil))
        if gdd < sil + 0.75 * (mat - sil):
            return "grain_fill", (gdd - sil - 0.25 * (mat - sil)) / (0.5 * (mat - sil))
        return "ripening", min(1.0, (gdd - sil - 0.75 * (mat - sil)) / (0.25 * (mat - sil)))

    def _kc(self, crop, stage, stage_frac):
        """Crop coefficient (kc) for the current stage — rises to a peak at
        flowering/grain-fill then falls at ripening. Multiplies ETo to get ETc."""
        if stage in ("emergence", "vegetative"):
            return crop.kc_ini
        if stage == "flowering":
            return crop.kc_ini + (crop.kc_mid - crop.kc_ini) * min(1.0, stage_frac * 2)
        if stage == "grain_fill":
            return crop.kc_mid
        if stage == "ripening":
            return crop.kc_mid - (crop.kc_mid - crop.kc_end) * stage_frac
        return crop.kc_ini

    def _root_depth(self, crop, gdd):
        """Roots grow deeper as the crop accumulates heat (gdd), up to max depth."""
        frac = min(1.0, gdd / max(1e-9, crop.gdd_maturity))
        return max(0.1, crop.root_depth_m * frac)

    def _lai(self, crop, gdd):
        """Leaf Area Index grows with heat (gdd) up to a max, then levels off."""
        frac = min(1.0, gdd / max(1e-9, crop.gdd_maturity))
        return crop.lai_max * frac * (2 - frac)

    def _solar_radiation(self, day, rain):
        """Estimate incoming sunlight (MJ/m2/day) from latitude + day-of-year,
        reduced by cloud cover (more clouds when it rains). Drives crop growth."""
        t_mean = (day["t_min"] + day["t_max"]) / 2.0
        solar_dec = 0.409 * math.sin((2 * math.pi / 365) * day["doy"] - 1.39)
        lat = self.weather.latitude_rad
        omega = math.acos(-math.tan(lat) * math.tan(solar_dec))
        dr = 1 + 0.033 * math.cos((2 * math.pi / 365) * day["doy"])
        ra = 24 * 60 / math.pi * 0.0820 * dr * (
            omega * math.sin(lat) * math.sin(solar_dec)
            + math.cos(lat) * math.cos(solar_dec) * math.sin(omega)
        )
        cloud = min(0.7, 0.1 + rain * 0.05)
        return ra * (0.25 + 0.5 * (1 - cloud))

    def _runoff(self, zone, rain, swc_frac):
        """SCS Curve-Number runoff: rain that doesn't soak in because the soil is
        already wet (swc_frac) or the rain is too intense."""
        cn = zone.soil.runoff_cn
        s_mm = 25.4 * (1000 / cn - 10)
        ia = 0.2 * s_mm
        if rain <= ia:
            return 0.0
        runoff = (rain - ia) ** 2 / (rain - ia + s_mm)
        k = 1.0 - max(0.0, min(1.0, swc_frac))
        return runoff * (0.6 + 0.4 * k)

    def simulate(self, policy, observations=None):
        """Advance the whole season day-by-day.

        Each day: (1) ask the policy how much to irrigate, (2) update soil water
        (rain + irrigation in, evapotranspiration + runoff + percolation out),
        (3) advance crop growth (gdd, stage, biomass), (4) record the state.
        Returns a list (one entry per day) of {zone_name: ZoneState}.
        """
        history = []
        day = 0
        n_days = self.field.season_length

        state = {}
        for zone in self.field.zones:
            taw0 = (zone.soil.fc - zone.soil.wp) * 0.3 * 1000.0
            init_dep = taw0 * (1.0 - zone.initial_swc_frac)
            state[zone.name] = {
                "gdd": 0.0,
                "depletion": init_dep,
                "swc": zone.initial_swc_frac,
                "biomass": 0.0,
                "stage": "emergence",
                "stage_frac": 0.0,
                "stress": 1.0,
                "taw_mm": taw0,
                "raw_mm": zone.crop.p_fraction * taw0,
                "cum_def": {"vegetative": 0.0, "flowering": 0.0, "grain_fill": 0.0, "ripening": 0.0},
                "n_days": {"vegetative": 0, "flowering": 0, "grain_fill": 0, "ripening": 0},
                "irrigation_used": 0.0,
                "cum_eta": 0.0,
                "cum_etc": 0.0,
            }

        for day in range(n_days):
            wd = self.weather.days[day]
            eto = wd["eto_mm"]
            rs = self._solar_radiation(wd, wd["rain_mm"])
            actions = policy.act({z.name: state[z.name] for z in self.field.zones}, day, wd["doy"], self.field)

            day_states = {}
            for zone in self.field.zones:
                zs = state[zone.name]
                crop = zone.crop
                gdd_inc = max(0.0, (wd["t_min"] + wd["t_max"]) / 2.0 - crop.t_base)
                zs["gdd"] += gdd_inc
                stage, stage_frac = self._stage_for_gdd(crop, zs["gdd"])
                kc = self._kc(crop, stage, stage_frac)
                root_depth = self._root_depth(crop, zs["gdd"])
                taw = (zone.soil.fc - zone.soil.wp) * root_depth * 1000.0
                raw = crop.p_fraction * taw
                depletion = max(0.0, min(taw, zs["depletion"]))
                if taw > 0:
                    if depletion <= raw:
                        ks = 1.0
                    else:
                        ks = max(0.0, (taw - depletion) / max(1e-9, taw - raw))
                else:
                    ks = 0.0

                etc = kc * eto
                et_actual = min(etc * ks, max(0.0, taw - depletion) + 1e-6)
                et_actual = max(0.0, et_actual)

                rain = wd["rain_mm"]
                runoff = self._runoff(zone, rain, zs["swc"])
                infiltration = min(max(0.0, rain - runoff), zone.soil.max_infiltration_mm_day)
                irrigation = actions.get(zone.name, 0.0)
                irrigation = min(max(0.0, irrigation), 200.0)

                new_dep = depletion + et_actual - infiltration - irrigation
                percolation = 0.0
                if new_dep < 0:
                    percolation = -new_dep
                    new_dep = 0.0
                if new_dep > taw:
                    new_dep = taw

                if taw > 0:
                    swc = (zone.soil.fc - zone.soil.wp) * (1.0 - new_dep / max(1e-9, taw)) + zone.soil.wp
                else:
                    swc = zone.soil.wp
                swc = max(zone.soil.wp, min(zone.soil.fc, swc))

                lai = self._lai(crop, zs["gdd"])
                fpar = 1.0 - math.exp(-crop.extinction_coef * lai)
                biol_inc = crop.rue * 0.5 * rs * fpar * max(0.0, min(1.0, ks))
                zs["biomass"] += biol_inc

                if stage in zs["cum_def"]:
                    zs["cum_def"][stage] += 1.0 - ks
                    zs["n_days"][stage] += 1
                zs["irrigation_used"] += irrigation
                zs["cum_eta"] += et_actual
                zs["cum_etc"] += etc
                zs["depletion"] = new_dep
                zs["swc"] = swc
                zs["stage"] = stage
                zs["stage_frac"] = stage_frac
                zs["stress"] = ks
                zs["taw_mm"] = taw
                zs["raw_mm"] = raw

                day_states[zone.name] = ZoneState(
                    zone=zone,
                    doy=wd["doy"],
                    dap=day + 1,
                    gdd=zs["gdd"],
                    stage=stage,
                    stage_frac=stage_frac,
                    swc_frac=swc,
                    depletion_mm=new_dep,
                    raw_mm=raw,
                    taw_mm=taw,
                    root_depth_m=root_depth,
                    kc=kc,
                    et_actual_mm=et_actual,
                    et_potential_mm=etc,
                    stress_factor=ks,
                    leaf_area_index=lai,
                    biomass_kg_ha=zs["biomass"],
                    cum_def_veg=zs["cum_def"]["vegetative"],
                    cum_def_flower=zs["cum_def"]["flowering"],
                    cum_def_grain=zs["cum_def"]["grain_fill"],
                    cum_def_rip=zs["cum_def"]["ripening"],
                    n_veg=zs["n_days"]["vegetative"],
                    n_flower=zs["n_days"]["flowering"],
                    n_grain=zs["n_days"]["grain_fill"],
                    n_rip=zs["n_days"]["ripening"],
                    rain_used_mm=infiltration,
                    irrigation_used_mm=irrigation,
                    runoff_mm=runoff,
                    percolation_mm=percolation,
                )

            if observations is not None:
                observations.append((day, wd["doy"], day_states))
            history.append(day_states)

        return history

    def final_yield_kg_ha(self, history, zone_name):
        zone = next(z for z in self.field.zones if z.name == zone_name)
        crop = zone.crop
        zs = history[-1][zone_name]
        ky = {"vegetative": crop.ky_veg, "flowering": crop.ky_flower, "grain_fill": crop.ky_grain, "ripening": crop.ky_rip}
        stage_slots = {
            "vegetative": ("veg", "cum_def_veg"),
            "flowering": ("flower", "cum_def_flower"),
            "grain_fill": ("grain", "cum_def_grain"),
            "ripening": ("rip", "cum_def_rip"),
        }
        rel = 1.0
        for stage, k in ky.items():
            n_slot, def_slot = stage_slots[stage]
            n = getattr(zs, f"n_{n_slot}")
            if n > 0:
                def_frac = getattr(zs, def_slot) / n
                rel *= max(0.0, 1.0 - k * min(1.0, def_frac))
        return crop.yield_kg_ha * rel
