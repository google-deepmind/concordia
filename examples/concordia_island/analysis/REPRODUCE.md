# Reproducing Concordia Island (arXiv:2612.16981)

This guide maps the simulations, psychometric evaluations, and qualitative
analyses in the Concordia Island paper
([arXiv:2612.16981](https://arxiv.org/abs/2612.16981)) to the open-source
commands in this directory.

## 1. Running the Paper Simulation Matrix

The paper evaluates **3 agent decision logics** (`esa`, `rational`, `minimal`)
across **2 exogenous shocks** (`job_loss`, `mugged`) using 5 shards of 20
residents (100 residents total, 13–14 simulated days):

```bash
export GOOGLE_API_KEY=<your-key>

for SHARD in 0 20 40 60 80; do
  python -m examples.concordia_island.run \
    --personas_date=brecksville_ohio \
    --population_offset=$SHARD \
    --agents=20 --ticks=104 \
    --agent_prefab=esa \
    --event_config=job_loss \
    --layoff_fraction=0.5 \
    --api_type=google_aistudio \
    --model_name=gemini-2.5-flash \
    --output_dir=./local_runs/job_loss_esa_shard_${SHARD}
done
```

Swap `--agent_prefab` (`esa`, `rational`, `minimal`) and `--event_config`
(`job_loss`, `mugged`) to run the remaining cells.

## 2. Psychometric Reliability & Shock Responses

Both analysis scripts accept either a bundled `data/paper_runs/` folder or a
folder written by `run.py --output_dir` (see `analysis/run_loader.py`).

Compute per-subscale Cronbach's $\alpha$ (items aligned by statement,
reverse-keyed items re-scored), one-way ICC(1,1), and pre- vs. post-shock
means:

```bash
python -m examples.concordia_island.analysis.psychometrics \
  --run_dir=examples/concordia_island/data/paper_runs/job_loss/gemini_2_5_flash_esa \
  --shock_tick=40
```

## 3. Framework-Based Qualitative Auditing & Bottom-Up HiCode (Section 4.5)

- **Deductive 12-dimension qualitative audit rubric:** See
  [`qualitative/audit_rubric.md`](qualitative/audit_rubric.md) for the exact
  dimension definitions, fixed composite weights (including `Thickness`), and
  Inhabited / Legible / Performed / Degenerate band thresholds.
- **Inductive 2-stage bottom-up HiCode pipeline:** Run open micro-coding and
  hierarchical L1/L2 clustering on any run folder:

```bash
export GOOGLE_API_KEY=<your-key>
python -m examples.concordia_island.analysis.qualitative.hicode_pipeline \
  --run_dir=examples/concordia_island/data/paper_runs/job_loss/gemini_2_5_flash_esa \
  --out_dir=/tmp/hicode_out \
  --stream=reflections \
  --sample_n=100
```

## 4. Interactive Inspection (Simulation Studio & 3D Viewer)

- **Simulation Studio (2D Map, Memory Visualizer, Agent Interview):**
  `python -m examples.concordia_island.ui.simulation_studio --port=9090`
- **3D Island Viewer:** See `examples/concordia_island/ui/world3d/README.md`.
