# AgriWorld — What We Built, in Plain English

*A one-page summary so you (the crop science student) can actually walk away
knowing what this is. No jargon you have to decode.*

---

## The one-sentence version

> "We built a robot that plays a video game of a farm, got really good at
> watering it, and it told us **how much crop you can grow with a limited
> amount of water**."

---

## The 5 pieces, explained like you're the farmer

We made 5 separate "workers." Each is one job. None of them need to be a math
genius to understand.

| # | Worker | Plain job | Like a farmer... |
|---|--------|-----------|------------------|
| 1 | **Simulator** | Computes the farm's water balance day by day (rain in, water lost, soil dries) | Doing the FAO-56 water-budget math by hand — but every day, automatically |
| 2 | **World model** | Saw thousands of simulated days, then *guessed* the rules of "how soil dries, how crops get stressed" | A student who learned the pattern from examples instead of memorizing the formula |
| 3 | **Planner** | Each morning asks "what if I water 0mm? 20mm? every day?" — imagines each future, picks the best, waters | You standing in the field thinking "should I water now or wait for the rain?" |
| 4 | **Perception** | Looks at a leaf photo and says "healthy / blight / rust / leaf spot" | Scouting the field for disease |
| 5 | **VLM (chatbot)** | Can see a photo AND talk about the farm in sentences | A farm advisor you can text |

---

## The one result that matters

**The planner grows a FULL crop (11 tons/hectare) using ~650mm of water.**

- A naive "just water when the soil is a bit dry" policy uses **4,475mm** for the same crop.
- That's a **~7x water saving** with zero yield loss.

Why? Because the planner only waters when the world model says water will
actually *relieve stress* — it doesn't waste water when rain is coming or the
soil is already wet.

---

## The water-response curve (your idea — and it worked)

We gave the planner a fixed water budget and asked "what yield do you get?"

| Water budget | Yield you get |
|--------------|---------------|
| 0 mm (rain only) | 2.0 t/ha |
| 300 mm | 5.0 t/ha |
| 500 mm | 10.8 t/ha |
| 650 mm | 11.0 t/ha (max) |
| 1000+ mm | still 11.0 t/ha (wasted) |

**The insight:** yield doesn't grow smoothly with water — there's a **"knee"**
around 300→500mm where extra water buys the most crop. And anything past
~650mm is pure waste. That tells a farmer **exactly how much water to budget.**

---

## The honest limits (don't forget these)

1. **It works in a simulation, not a real farm yet.** The simulator assumes you
   know the soil's exact properties and the weather forecast. Real farms have
   surprises.
2. **The chatbot (VLM) is NOT trustworthy yet.** It makes up facts and gives
   wrong advice. It's a demo, not a tool.
3. **It's an advisor, not a replacement.** It says "water zone 3 on Thursday" —
   but a human still checks the crop, runs the pump, and handles the unexpected.

---

## The one question that decides if this is real research

> **Does the simulator match your actual farm?**

That's what your farm access is for. If the simulation is faithful to your
field, the whole thing is genuinely useful. If not, we learn what it got wrong
— which is itself a useful finding.

---

## What you should be able to say out loud after reading this

- There are 5 pieces: simulator, world model, planner, perception, chatbot.
- The planner grows a full crop with ~650mm instead of naive ~4,475mm.
- The yield-vs-water curve has a knee around 300-500mm; past ~650mm is waste.
- It's validated in simulation only; the next step is testing it on a real farm.
- The chatbot isn't ready yet; the water parts are the strong parts.