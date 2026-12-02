# Abbreviations used in this file:
#   swc  : soil water content fraction (0=at wilting point/bone dry,
#          1=at field capacity/full)
#   doy  : Day Of Year (1-365)
#
# A "policy" is any object with an `act(state, day, doy, field)` method that
# returns how much to irrigate each zone today (in mm). The baselines below are
# simple rules; the world-model planner is also a policy.


class Policy:
    def act(self, zone_state, day, doy, field):
        raise NotImplementedError


class NoIrrigation(Policy):
    def act(self, zone_state, day, doy, field):
        return {name: 0.0 for name in zone_state}


class FixedSchedule(Policy):
    """Irrigate a fixed depth every N days, starting day `start`."""

    def __init__(self, mm=30.0, interval_days=7, start_day=0):
        self.mm = mm
        self.interval = interval_days
        self.start = start_day

    def act(self, zone_state, day, doy, field):
        out = {}
        for name in zone_state:
            out[name] = self.mm if (day - self.start) % self.interval == 0 else 0.0
        return out


class MoistureThreshold(Policy):
    """Irrigate any zone whose soil moisture dips below a fraction of field capacity.

    Decision variable (q) covers the range [0, 1]; optimal is data-dependent.
    """

    def __init__(self, threshold_swc=0.4, depth_mm=30.0):
        self.threshold = threshold_swc
        self.depth = depth_mm

    def act(self, zone_state, day, doy, field):
        out = {}
        for name, zs in zone_state.items():
            swc = zs["swc"]
            out[name] = self.depth if swc < self.threshold else 0.0
        return out


class StageAwareThreshold(Policy):
    """Threshold irrigation, but relax the threshold (irrigate more eagerly)
    during flowering and grain fill — the water-sensitive stages.
    """

    def __init__(self, base_threshold=0.4, depth_mm=30.0, sensitive_threshold=0.6):
        self.threshold = base_threshold
        self.depth = depth_mm
        self.sens_threshold = sensitive_threshold

    def act(self, zone_state, day, doy, field):
        out = {}
        for name, zs in zone_state.items():
            stage = zs.get("stage", "vegetative")
            thresh = self.sens_threshold if stage in ("flowering", "grain_fill") else self.threshold
            out[name] = self.depth if zs["swc"] < thresh else 0.0
        return out