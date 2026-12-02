import random
from dataclasses import dataclass

from sim.models import Field, Zone
from sim.policies import Policy
from sim.simulator import Simulator
from sim.weather import WeatherSeason

# Abbreviations used in this file:
#   swc_frac : soil water content as a fraction
#   (See sim/simulator.py (ZoneState) for the full list of state abbreviations.)


@dataclass
class Episode:
    field: Field
    weather: WeatherSeason
    history: list
    results: dict
    seed: int
    observations: list


def run_episode(field, weather_seed, policy, latitude_deg=None):
    lat = latitude_deg if latitude_deg is not None else field.latitude_deg
    weather = WeatherSeason(
        lat,
        field.planting_doy,
        field.season_length,
        seed=weather_seed,
    )
    sim = Simulator(field, weather)
    observations = []
    history = sim.simulate(policy, observations=observations)
    results = {}
    for zone in field.zones:
        yield_ = sim.final_yield_kg_ha(history, zone.name)
        irr_zone = sum(day[zone.name].irrigation_used_mm for day in history)
        stress = sum(day[zone.name].stress_factor for day in history) / max(1, len(history))
        et_act = sum(day[zone.name].et_actual_mm for day in history)
        et_pot = sum(day[zone.name].et_potential_mm for day in history)
        results[zone.name] = {
            "yield_kg_ha": yield_,
            "irrigation_mm": irr_zone,
            "final_swc": history[-1][zone.name].swc_frac,
            "mean_stress": stress,
            "et_actual_mm": et_act,
            "et_potential_mm": et_pot,
            "biomass_kg_ha": history[-1][zone.name].biomass_kg_ha,
        }
    return Episode(
        field=field,
        weather=weather,
        history=history,
        results=results,
        seed=weather_seed,
        observations=observations,
    )


def generate_episodes(field, policy, seeds, latitude_deg=None):
    episodes = []
    for seed in seeds:
        ep = run_episode(field, seed, policy, latitude_deg=latitude_deg)
        episodes.append(ep)
    return episodes