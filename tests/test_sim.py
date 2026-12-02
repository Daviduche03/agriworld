import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, Field, Zone, TOMATO, CLAY_LOAM
from sim.policies import NoIrrigation, FixedSchedule, MoistureThreshold, StageAwareThreshold
from sim.harness import run_episode, generate_episodes


def build_field():
    zones = [
        Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0),
        Zone(name="z2", crop=TOMATO, soil=CLAY_LOAM, area_ha=1.0),
    ]
    return Field(zones, latitude_deg=9.0, planting_doy=90, season_length=180)


def test_all():
    test_policies_run_and_are_sane()
    test_irrigation_helps()
    test_determinism()
    test_season_len_history()
    test_water_balance_conservation()
    print("all tests passed")


def test_policies_run_and_are_sane():
    field = build_field()
    for policy in [
        NoIrrigation(),
        FixedSchedule(mm=20.0, interval_days=7),
        MoistureThreshold(threshold_swc=0.4, depth_mm=25.0),
        StageAwareThreshold(),
    ]:
        for seed in [1, 2, 3]:
            ep = run_episode(field, seed, policy)
            for zone in field.zones:
                r = ep.results[zone.name]
                assert r["yield_kg_ha"] > 0, (type(policy).__name__, zone.name, r)
                assert r["yield_kg_ha"] < zone.crop.yield_kg_ha * 1.1
                assert 0.0 <= r["mean_stress"] <= 1.0
                assert 0.0 <= r["final_swc"] <= 1.0
                assert r["et_actual_mm"] >= 0.0
                assert r["irrigation_mm"] >= 0.0


def test_irrigation_helps():
    field = build_field()
    yields_none = []
    yields_irr = []
    for seed in range(1, 6):
        ep_none = run_episode(field, seed, NoIrrigation())
        ep_irr = run_episode(field, seed, MoistureThreshold(threshold_swc=0.45, depth_mm=25.0))
        yields_none.append(ep_none.results["z1"]["yield_kg_ha"])
        yields_irr.append(ep_irr.results["z1"]["yield_kg_ha"])
    assert sum(yields_irr) > sum(yields_none), (sum(yields_none), sum(yields_irr))


def test_determinism():
    field = build_field()
    a = run_episode(field, 42, MoistureThreshold())
    b = run_episode(field, 42, MoistureThreshold())
    for name in a.results:
        for k, v in a.results[name].items():
            assert v == b.results[name][k], (name, k, v, b.results[name][k])


def test_season_len_history():
    field = build_field()
    ep = run_episode(field, 7, NoIrrigation())
    assert len(ep.history) == field.season_length
    assert set(ep.history[0].keys()) == {"z1", "z2"}


def test_water_balance_conservation():
    field = build_field()
    for policy in [
        NoIrrigation(),
        MoistureThreshold(threshold_swc=0.45, depth_mm=20.0),
        FixedSchedule(mm=15.0, interval_days=5),
    ]:
        ep = run_episode(field, 3, policy)
        for zone in field.zones:
            name = zone.name
            prev_storage = None
            prev_taw = None
            for day in ep.history:
                s = day[name]
                storage = s.taw_mm - s.depletion_mm
                if prev_storage is not None:
                    delta_in = s.rain_used_mm + s.irrigation_used_mm - s.percolation_mm - s.et_actual_mm
                    taw_growth = s.taw_mm - prev_taw
                    expected = prev_storage + delta_in + taw_growth
                    assert abs(storage - expected) < 1e-6, (
                        type(policy).__name__, name, s.dap, storage, expected
                    )
                prev_storage = storage
                prev_taw = s.taw_mm


if __name__ == "__main__":
    test_all()

    field = build_field()
    print("\nCompare on 10 seasons, maize zone (z1):")
    rows = {
        "no irrigation": [],
        "fixed 20mm/7d": [],
        "moisture 0.40": [],
        "stage aware": [],
    }
    pols = [
        ("no irrigation", NoIrrigation()),
        ("fixed 20mm/7d", FixedSchedule(mm=20.0, interval_days=7)),
        ("moisture 0.40", MoistureThreshold(threshold_swc=0.40, depth_mm=25.0)),
        ("stage aware", StageAwareThreshold()),
    ]
    for seed in range(10, 20):
        for label, p in pols:
            ep = run_episode(field, seed, p)
            rows[label].append(ep.results["z1"])
    print(f"{'policy':<16}{'yield t/ha':>12}{'irr mm':>10}{'stress':>9}")
    for label, lst in rows.items():
        n = len(lst)
        y = sum(r["yield_kg_ha"] for r in lst) / n / 1000
        irr = sum(r["irrigation_mm"] for r in lst) / n
        st = sum(1.0 - r["mean_stress"] for r in lst) / n
        print(f"{label:<16}{y:>12.2f}{irr:>10.1f}{st:>9.3f}")
