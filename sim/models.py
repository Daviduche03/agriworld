from dataclasses import dataclass, field


@dataclass
class CropProfile:
    """Parameters describing a crop's growth and water needs.

    Abbreviation reference:
      t_base / t_upper : temperature thresholds (°C) — growth only happens
                         between these. GDD (Growing Degree Days, a heat sum)
                         accumulates by (mean temp - t_base) each day.
      gdd_emergence    : GDD needed for the seed to sprout/emerge.
      gdd_silking      : GDD needed to reach the flowering / silking stage
                         (the most water-sensitive stage for maize).
      gdd_maturity     : GDD needed to fully mature the crop.
      kc_ini/mid/end   : crop coefficient (Kc) at initial, mid, and end growth.
                         FAO-56 uses Kc to convert reference evaporation (ETo)
                         into the actual crop water demand (ETc = Kc * ETo).
      root_depth_m     : how deep roots grow (m) — determines how much soil
                         water the plant can reach.
      p_fraction       : the fraction of available water the crop can use
                         before it starts to get stressed (0.5 = half the
                         available water used before stress begins).
      ky_veg/flower/grain/rip : FAO-33 yield response factor (Ky) per growth
                         stage. Higher Ky = that stage loses more yield per
                         unit of water stress (e.g. flowering Ky 1.5 is very
                         sensitive).
      yield_kg_ha      : potential (unstressed) yield in kg per hectare.
      harvest_index    : fraction of total biomass that is the harvestable
                         grain (the rest is leaves/stalks).
      lai_max          : maximum Leaf Area Index (how much leaf surface the
                         canopy reaches).
      extinction_coef  : how strongly the canopy shades the ground (used to
                         compute intercepted sunlight for growth).
      rue              : Radiation Use Efficiency — biomass (g) produced per
                         unit of sunlight intercepted (MJ).
    """
    name: str
    t_base: float = 10.0
    t_upper: float = 34.0
    gdd_emergence: float = 100.0
    gdd_silking: float = 900.0
    gdd_maturity: float = 1500.0
    kc_ini: float = 0.30
    kc_mid: float = 1.20
    kc_end: float = 0.60
    root_depth_m: float = 1.2
    p_fraction: float = 0.55
    ky_veg: float = 0.4
    ky_flower: float = 1.5
    ky_grain: float = 0.8
    ky_rip: float = 0.25
    yield_kg_ha: float = 11000.0
    harvest_index: float = 0.5
    lai_max: float = 6.0
    extinction_coef: float = 0.6
    rue: float = 3.5


def _crop(name, **kw):
    base = dict(
        name=name,
        t_base=10.0,
        t_upper=34.0,
        gdd_emergence=100.0,
        gdd_silking=900.0,
        gdd_maturity=1500.0,
        kc_ini=0.30,
        kc_mid=1.20,
        kc_end=0.60,
        root_depth_m=1.2,
        p_fraction=0.55,
        ky_veg=0.4,
        ky_flower=1.5,
        ky_grain=0.8,
        ky_rip=0.25,
        yield_kg_ha=11000.0,
        harvest_index=0.5,
        lai_max=6.0,
        extinction_coef=0.6,
        rue=3.5,
    )
    base.update(kw)
    return CropProfile(**base)


MAIZE = _crop(
    "maize",
    t_base=10.0,
    t_upper=34.0,
    gdd_emergence=100.0,
    gdd_silking=900.0,
    gdd_maturity=1500.0,
    kc_ini=0.30,
    kc_mid=1.20,
    kc_end=0.60,
    root_depth_m=1.2,
    p_fraction=0.55,
    ky_veg=0.4,
    ky_flower=1.5,
    ky_grain=0.8,
    ky_rip=0.25,
    yield_kg_ha=11000.0,
    harvest_index=0.5,
)


WHEAT = _crop(
    "wheat",
    t_base=0.0,
    t_upper=32.0,
    gdd_emergence=90.0,
    gdd_silking=1200.0,
    gdd_maturity=1800.0,
    kc_ini=0.35,
    kc_mid=1.15,
    kc_end=0.30,
    root_depth_m=1.0,
    p_fraction=0.60,
    ky_veg=0.2,
    ky_flower=0.6,
    ky_grain=0.5,
    ky_rip=0.4,
    yield_kg_ha=8000.0,
    harvest_index=0.45,
    lai_max=5.5,
)


TOMATO = _crop(
    "tomato",
    t_base=10.0,
    t_upper=32.0,
    gdd_emergence=100.0,
    gdd_silking=700.0,
    gdd_maturity=1200.0,
    kc_ini=0.60,
    kc_mid=1.15,
    kc_end=0.80,
    root_depth_m=0.7,
    p_fraction=0.40,
    ky_veg=0.4,
    ky_flower=1.1,
    ky_grain=1.1,
    ky_rip=0.5,
    yield_kg_ha=45000.0,
    harvest_index=0.6,
    lai_max=3.5,
)


@dataclass
class SoilProfile:
    """Soil water-holding parameters (FAO-56).

    Abbreviation reference:
      fc : Field Capacity — the fraction of soil volume that holds water
           after gravity drains it (i.e. the "full" or upper water limit).
           Water above this drains away (percolation/runoff).
      wp : Wilting Point — the fraction of soil volume below which the plant
           can no longer extract water (the "empty" or lower limit).
      depth_m           : soil depth (m) contributing to the water store.
      max_infiltration_mm_day : how much rain can soak in per day (mm); any
           more becomes runoff.
      runoff_cn         : SCS Curve Number — an index of how readily water
           runs off instead of soaking in (higher = more runoff).
    The difference (fc - wp) is the water a plant can actually use, called the
    Total Available Water (TAW). See total_available_water_mm below.
    """
    name: str
    fc: float
    wp: float
    depth_m: float = 1.0
    max_infiltration_mm_day: float = 200.0
    runoff_cn: float = 70.0

    @property
    def total_available_water_mm(self):
        """TAW = (fc - wp) * depth * 1000. Water usable by the crop, in mm."""
        return (self.fc - self.wp) * self.depth_m * 1000.0


LOAM = SoilProfile(name="loam", fc=0.30, wp=0.12, depth_m=1.0)
SANDY_LOAM = SoilProfile(name="sandy_loam", fc=0.20, wp=0.06, depth_m=1.0)
CLAY_LOAM = SoilProfile(name="clay_loam", fc=0.38, wp=0.18, depth_m=1.0)


@dataclass
class Zone:
    name: str
    crop: CropProfile
    soil: SoilProfile
    area_ha: float = 1.0
    initial_swc_frac: float = 0.7


@dataclass
class Field:
    zones: list
    latitude_deg: float = 6.0
    planting_doy: int = 120
    season_length: int = 200

    @property
    def total_area_ha(self):
        return sum(z.area_ha for z in self.zones)