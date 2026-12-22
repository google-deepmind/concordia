# Concordia Island 3D World Viewer

An interactive Three.js 3D viewer and atlas generator for **Concordia Island**
simulations, designed to be forward-compatible with both procedural islands and
open-data geospatial city atlases (two-tier `poly_buildings` + `inst_*.bin`,
cutaway interior scene graphs, and building provenance modes).

## Play as a resident

In **Play Mode**, you take turns as one resident in a live simulation. The game
resolves your actions, and a language model controls the other residents. To
watch a recorded run or preview the map without a model, skip to the
[replay viewer](#quickstart).

### Install and start a game

Use Python 3.12 or later, Git, Bash, and a browser with WebGL and JavaScript
enabled. The browser needs network access to `unpkg.com` to load Three.js.
Install from source because the example and its resident files live outside the
Python package. If you already have the repository, start at its root and skip
the first two commands:

```bash
git clone https://github.com/google-deepmind/concordia.git
cd concordia
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[google]' pyyaml scipy
```

This example uses Gemini. Create a
[Google AI Studio API key](https://aistudio.google.com/apikey) with access to
the selected model. A turn can involve multiple API calls and incur charges.
Your actions and dialogue can appear in prompts sent to the provider, so keep
sensitive information out of the game.

Enter the key at the hidden terminal prompt, not in the browser or on the
command line. Run these commands from the repository root in the same shell:

```bash
read -rs -p 'Google AI Studio API key: ' GOOGLE_API_KEY
```

Then export the key and launch Play Mode:

```bash
export GOOGLE_API_KEY
python -m examples.concordia_island.play \
  --player='Debra White' --port=8789 --agent_prefab=esa \
  --api_type=google_aistudio --model_name=gemini-flash-latest
```

Keep the terminal open and follow the URL it prints. For Debra, open
<http://127.0.0.1:8789/?atlas=concordia_island_3d&run=play&play=Debra%20White>.
The `play` parameter opens the Play drawer in the Three.js viewer. To change
characters, restart with a different `--player` rather than editing the URL.
Play Mode builds the island map and streams the simulation to the viewer. You
don't need a preview crowd, a saved run, or a separate replay server.

To use a different provider, replace `.[google]` in the install command and
change both `--api_type` and `--model_name` in the launch command:

-   **OpenAI:** Install `.[openai]`, export `OPENAI_API_KEY` instead of
    `GOOGLE_API_KEY`, and use `--api_type=openai` with a model you can access.
-   **Ollama:** Install `.[ollama]`, start [Ollama](https://ollama.com/) with a
    local model, and use `--api_type=ollama` with the model name shown by
    `ollama list`. Skip the API key steps.

### Choose how residents make decisions

`--agent_prefab=esa` (the default) uses the **Enacted Self Agent** for you and
other residents. In the Play drawer, expand **What You See** to explore your
character's perspective. The viewer shows sections when they have content:

-   `WorkingMemory` highlights what your character has in mind.
-   `SituationPerception` describes the current situation. `SelfPerception`
    describes how your character sees themselves.
-   `EmotionalExperience` describes feelings, while `EmotionalExpression`
    describes how your character might show them.
-   `MovementDecision` considers whether to stay or move. `PersonBySituation`
    suggests what your character might do. You still choose the action.
-   `ExperienceReflection` reports your character's scheduled measurements
    separately from the decision inputs. Results may not appear on the first
    turn. Only `esa` enables these measurements in Play Mode.

For fewer language model calls and potentially faster turns, replace
`--agent_prefab=esa` with `--agent_prefab=minimal`. This also reduces the
context in **What You See**. You can also try `--agent_prefab=entity` or
`--agent_prefab=rational` without changing the model provider.

### Take your first turn

Debra White lives in Sunset Apartments and coordinates youth and family support
workshops at the community center. To play someone else, set `--player` to the
exact `name` from a resident file in
`examples/concordia_island/personas/populations/concordia_island_100/`.

1.  Find your character by the green diamond (plumbob) overhead and the yellow
    ring on the ground. In the **Play** drawer on the right, expand **Character
    Bio & Formative Memories** to learn about your character.
2.  Expand the sections under **What You See** to review your observations. You
    see your character's perspective, not other residents' private memories.
3.  When **YOUR TURN** appears, scroll down the drawer to **Call to Action**.
    For a two-hour activity prompt, enter a numbered plan. For example:

    ```text
    1. Walk to the community center and check the workshop room.
    2. Arrange chairs in a circle and lay out supplies.
    3. Ask any neighbors who arrive what their families need.
    ```

4.  Click **Take action** and wait for the simulation to resolve the plan. If a
    dialogue prompt appears, type what Debra says, such as “What would make the
    workshop useful for your family?” Click **Say it** to respond. You can also
    submit either kind of turn with **Ctrl+Enter** (**⌘+Enter** on Mac).

Leave **Auto-Sim (AI)** off to make your own decisions. Turning it on hands the
current prompt and subsequent turns to your character's AI. The simulation can
then advance and incur API charges without waiting for you. Turn it off to take
back control at the next prompt.

### Explore the island

Camera controls don't move your character. To travel, include a destination in
your next plan. Use these controls to look around:

-   **Center** follows your character. **1st-Person** takes you to your
    character's eye level.
-   **Street** moves the camera to street level. **Aerial** shows the island
    from above.
-   **WASD** moves the camera and stops following your character. Hold **Shift**
    to move faster. Use **Q/E** to change altitude and **R/F** to tilt.
-   Drag to orbit, right-drag to look around, and scroll to zoom.

### Manage the session

-   **One player per server:** Use a single tab. If the connection drops, reload
    the page and check the current prompt before submitting again. Stop the
    server with **Ctrl+C** and run `unset GOOGLE_API_KEY` when you're done.
    Restarting the server starts a new game, not a saved session.
-   **Blank 3D view:** Check WebGL support and whether the browser can load the
    Three.js modules from `unpkg.com`.
-   **Game length and cost:** `--agents` counts all active residents, including
    you. `--ticks` limits the number of simulation steps, not dialogue turns.
    The game prioritizes housemates and coworkers when selecting the other
    residents. Use fewer residents or steps to reduce model usage.
-   **Remote machine:** Keep the server on loopback. From your own computer, run
    `ssh -N -L 127.0.0.1:8789:127.0.0.1:8789 remote-host`, replacing
    `remote-host` with your SSH host. Leave the tunnel open and use the same
    browser URL. Don't expose the server publicly.
-   **Port in use:** Choose a free port with `--port` and use that port in the
    browser and tunnel.
-   **Model error:** Check the server terminal for details. Verify your key,
    model access, and quota. If needed, set `--model_name` to a Gemini model
    available to your account and restart the game.

## Quickstart

Use the following steps for the **replay viewer** only.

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

These controls apply to the replay viewer:

- **Orbit / Move:** Drag to orbit, scroll to zoom, `WASD` move, `Q`/`E`
  altitude, `R`/`F` pitch, `Space` play/pause timeline, `H` toggle clean UI.
- **Inspect:** Click any resident (or pick from the agent dropdown) to follow
  them and view their **Memories**, **Household**, **Chats**, and **Gear &
  Bio**. Click an indoor resident or **Inside** to open the cutaway view.
- **URL Parameters:** `?atlas=<id>&run=<id>&t=<tick>&clean=1&focus=<place_id>`
