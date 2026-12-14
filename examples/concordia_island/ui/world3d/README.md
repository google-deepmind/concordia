# Concordia Island 3D World Viewer

An interactive Three.js 3D viewer and atlas generator for **Concordia Island**
simulations, designed to be forward-compatible with both procedural islands and
open-data geospatial city atlases (two-tier `poly_buildings` + `inst_*.bin`,
cutaway interior scene graphs, and building provenance modes).

## Quickstart

### 1. Generate the 3D Island Atlas & Preview Crowd

```bash
python -m examples.concordia_island.ui.world3d.make_island_world \
    --out_dir=/tmp/world3d
```

This writes:

- `atlas_concordia_island_3d.json` — 320×240 cell (6.4 km × 4.8 km) sculpted
  island matching the `concordia_island_1000` `TownSpec` (Harbour Town CBD,
  11 neighborhoods, 152 places, 5 residential complexes, lagoon, beaches,
  leeward hills, and lighthouse).
- `history_synthetic_concordia_island_3d.json` — seeded synthetic preview
  crowd (pass `--island_atlas_only` to skip).

### 2. Launch the Local 3D Viewer

```bash
python -m examples.concordia_island.ui.world3d.serve_world3d \
    --data_dir=/tmp/world3d --port=8771
```

Open `http://127.0.0.1:8771/?atlas=concordia_island_3d&run=synthetic_concordia_island_3d`.

### 3. View a Real Local Simulation Run

Export any local run folder containing `*_memories.json` (including the bundled
`data/paper_runs/` runs):

```bash
python -m examples.concordia_island.ui.world3d.export_local_run \
    --run_dir=examples/concordia_island/data/paper_runs/job_loss/gemini_2_5_flash_esa \
    --out_dir=/tmp/world3d \
    --run_name=paper_job_loss
```

Then open:
`http://127.0.0.1:8771/?atlas=concordia_island_3d&run=paper_job_loss`

## Concordia Island Personas Tailored to the 3D Map

A ready-to-use 100-resident persona set for the island is included at
`examples/concordia_island/personas/populations/concordia_island_100/`. It was
generated with the two commands below (`--num_agents=100 --seed=42`), so every
`home_place` is a unit in one of the island's residential complexes
(`sunset_apartments`, `coral_village`, `palm_heights`, `ocean_view_estates`,
`paradise_point`) and every `work_place` is a place in the
`concordia_island_1000` setting and in the 3D atlas. `roster.json` is the stage
one roster; `metadata.json` records `setting_preset: concordia_island_1000`, so
`run.py` picks the matching places automatically:

```bash
python -m examples.concordia_island.run --personas_date=concordia_island_100
```

To generate a different or larger population (up to 1,000 residents), first
write a roster, then expand it into persona files that `run.py
--personas_date` can load:

```bash
python -m examples.concordia_island.personas.populations.generate_population \
    --setting=concordia_island_1000 --num_agents=1000 --seed=42 \
    --output_path=/tmp/concordia_island_1000_roster.json

python -m examples.concordia_island.personas.generate_personas \
    --input_roster=/tmp/concordia_island_1000_roster.json \
    --date_label=concordia_island_1000
```

## Viewer Controls

- **Orbit / Move:** Drag to orbit, scroll to zoom, `WASD` move, `Q`/`E`
  altitude, `R`/`F` pitch, `Space` play/pause timeline, `H` toggle clean UI.
- **Inspect:** Click any resident (or pick from the agent dropdown) to follow
  them and view their **Memories**, **Household**, **Chats**, and **Gear &
  Bio**. Click an indoor resident or **Inside** to open the cutaway view.
- **URL Parameters:** `?atlas=<id>&run=<id>&t=<tick>&clean=1&focus=<place_id>`
