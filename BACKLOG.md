# AgriWorld — Backlog & Known Limits

A living list of the system's current limits and the work needed to address them.
Nothing here is "done" — these are the honest gaps.

---

## Known Limits & Next Steps

### 1. Validated in simulation, not on a real farm (HIGHEST PRIORITY)
- [ ] Everything works against the simulator as "ground truth."
- [ ] Simulator assumes known soil properties (field capacity, wilting point).
- [ ] Assumes perfect weather forecasts.
- [ ] Ignores pests, disease, nutrient deficits, machinery failures.
- [ ] Assumes uniform soil within a zone.
- [ ] **Action:** build a real-farm data collection plan; validate the simulator against an actual field.

### 2. World model is a biased (mean-regressing) predictor
- [ ] Regresses toward the mean; exact predicted numbers can't be trusted.
- [ ] Good for *relative* rollouts (why the planner works), weak on *absolute* values.
- [ ] MAE: stress ~0.13, biomass ~810 kg/ha.
- [ ] **Action:** improve loss / calibration; or accept relative-only usage.

### 3. Only handles what it was trained on (narrow coverage)
- [ ] **Crops:** maize tested; wheat/tomato profiles defined but untested.
- [ ] **Soils:** works on loam/clay; sandy soil weaker (trained mainly on loam).
- [ ] **Actions:** irrigation only (watering depth). No fertilizer / pesticide / density.
- [ ] **Zones:** single zone; multi-zone / multi-field scaling untested.
- [ ] **Action:** broaden training data (soils, crops, actions) OR keep scoped and be explicit.

### 4. Planner is myopic in time
- [ ] MPC planner looks ~10 days ahead only.
- [ ] Can't see that water matters most during flowering (weeks later).
- [ ] Seen in the budget curve: limited water is allocated poorly across a season.
- [ ] **Action:** season-aware planner (weight stress by growth-stage sensitivity, longer horizon).

### 5. VLM (chatbot) is not trustworthy
- [ ] Makes up facts (e.g., defined GDD as "grain dilution factor").
- [ ] Gave wrong advice (irrigation at ripening stage).
- [ ] **Action:** fine-tune the VLM on agronomy knowledge before any real use.

### 6. Economics are simulated
- [ ] Profit figures use assumed water/crop prices.
- [ ] Real pumping cost, labor, equipment, and crop prices would change numbers.
- [ ] Pattern is robust; exact values are not.
- [ ] **Action:** gather real local prices (Nigeria) and re-run economics.

### 7. Advisory, not autonomous
- [ ] Tells the user what to do; a human still runs the pump, checks the crop.
- [ ] **Action:** clarify scope as decision-support tool, not replacement.

---

## Ideas / Future Work (not yet planned)
- Replace GRU world model with a transformer (heavier; likely not needed — see discussion).
- Train a policy network (RL) to replace the planner's online search.
- Multi-modal unified model (vision + sensor + text) — the VLM direction.
- Scale to multiple zones / whole fields.