# AgriWorld

Efficient farm world-model + MPC planner: FAO-56 simulator, GRU world model, irrigation planner, crop perception, VLM advisor.

Start here: [README_PLAIN.md](./README_PLAIN.md) (plain-English summary) + [BACKLOG.md](./BACKLOG.md) (limits / next steps).

## Layout
- `sim/` - FAO-56 water-balance simulator (`simulator.py`, `models.py`, `weather.py`)
- `world/` - GRU world model (`model.py`, `dataset.py`) + MPC planner (`planner.py`)
- `perception/` - leaf disease classifier
- `pipeline/` - budget experiments, VLM eval/finetune, data prep
- `firmware/device/` - int8 quantized GRU for ESP32-S3
- `data/dataset_summary.json`, `data/manifest.json` - dataset indexes only
- `results/budget_curve.json`, `results/econ_profit_data.json` - small result curves

## Note
Weights, images, and full datasets are NOT in this repo (see `.gitignore`). Train via `world/train.py` + `sim/harness.py`, or pull data with `pipeline/` Modal scripts.

Result: 11 t/ha with ~650mm vs naive ~4475mm (~7x saving). See `README_PLAIN.md`.
