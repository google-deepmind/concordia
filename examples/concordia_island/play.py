# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Play one resident in the Island simulation through a local 3D browser UI."""

import argparse
from collections.abc import Sequence
import hashlib
import json
import logging
import os
import pathlib
import re
import tempfile
import threading
from typing import Any

from absl import flags
from concordia.contrib import language_models
from concordia.language_model import language_model
from examples.concordia_island import human_player
from examples.concordia_island import island_simulation
from examples.concordia_island.personas import generator
from examples.concordia_island.sim import agents as agents_lib
from examples.concordia_island.sim import conversation
from examples.concordia_island.sim import locations
from examples.concordia_island.ui.world3d import make_island_world
from examples.concordia_island.ui.world3d import play_server
import numpy as np

_PREFABS = ('esa', 'entity', 'rational', 'minimal')
_POPULATION = (
    pathlib.Path(generator.DEFAULT_PERSONAS_BASE_PATH) / 'concordia_island_100'
)


def _embed(text: str) -> np.ndarray:
  """Local bag-of-words memory retrieval without a second model download."""
  tokens = re.findall(r'\w+', text.casefold())
  indices = [
      int.from_bytes(hashlib.blake2b(t.encode(), digest_size=2).digest(), 'big')
      % 2048
      for t in tokens
  ]
  return np.bincount(indices, minlength=2048).astype(np.float32)


def residents(player: str, agents: int) -> list[generator.PersonaData]:
  """Select the requested resident, then prioritize housemates and coworkers."""
  population = generator.load_personas(date_label=str(_POPULATION))
  if player not in population:
    raise ValueError(
        f'Unknown resident {player!r}. Choose from: {", ".join(population)}'
    )
  if not 2 <= agents <= len(population):
    raise ValueError(f'--agents must be between 2 and {len(population)}.')
  human = population.pop(player)
  others = sorted(
      population.values(),
      key=lambda p: (
          p.home_place != human.home_place,
          p.work_place != human.work_place,
          p.name,
      ),
  )
  return [human, *others[: agents - 1]]


def _config(p: generator.PersonaData) -> agents_lib.AgentConfig:
  return agents_lib.AgentConfig(
      name=p.name,
      home_place=p.home_place,
      work_place=p.work_place,
      personality=p.personality,
      backstory=p.original_backstory,
      age=p.age,
      gender=p.gender,
      sexual_orientation=p.sexual_orientation,
      ethnicity=p.ethnicity,
      political_orientation=p.political_orientation,
      hobbies=p.hobbies,
      relationship_status=p.relationship_status,
      neighborhood=p.neighborhood,
  )


class _PlayModel(language_model.LanguageModel):
  """Surface provider failures even in components with optional model calls."""

  def __init__(
      self, model: language_model.LanguageModel, session: human_player.Session
  ):
    self._model = model
    self._session = session

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    try:
      text = self._model.sample_text(prompt, **kwargs)
      if not text.strip():
        raise language_model.InvalidResponseError('Model returned empty text.')
      return text
    except Exception as error:
      logging.exception('Text generation failed')
      self._session.close(error)
      raise

  def sample_choice(
      self, prompt: str, responses: Sequence[str], *, seed: int | None = None
  ):
    try:
      return self._model.sample_choice(prompt, responses, seed=seed)
    except Exception as error:
      logging.exception('Choice generation failed')
      self._session.close(error)
      raise


def _simulate(
    session: human_player.Session,
    cast: Sequence[generator.PersonaData],
    model: language_model.LanguageModel,
    ticks: int,
    agent_prefab: str,
) -> None:
  """Run the normal async Island GM, replacing only the chosen resident."""
  try:
    metadata = json.loads((_POPULATION / 'metadata.json').read_bytes())
    sim = island_simulation.IslandConcordiaSimulation(
        agent_configs=[_config(p) for p in cast],
        player_session=session,
        personas={p.name: p for p in cast},
        model=_PlayModel(model, session),
        embedder=_embed,
        max_ticks=ticks,
        agent_prefab=agent_prefab,
        experience_sampling=agent_prefab == 'esa',
        setting=metadata['setting_preset'],
    )
    gm = sim.game_masters[0]
    dialogue = gm.get_component(conversation.DEFAULT_ASYNC_CONVERSATION_KEY)
    dialogue.observe_live(session.name, session.observe)
    clock = gm.get_component('clock')
    places = gm.get_component('locations')

    def refresh() -> None:
      session.set_scene(
          clock.get_pre_act_value().strip(),
          places.get_state()['entity_locations'],
          tick=clock.current_tick,
      )

    session.refresh_scene = refresh
    refresh()
    session.observe(
        locations.get_initial_observation(
            agent_name=session.name,
            home_place=cast[0].home_place,
            time=session.snapshot()['time'],
            setting=metadata['setting_preset'],
        )
    )
    sim.play(step_callback=lambda _: refresh())
    refresh()
  except Exception as error:
    session.close(error)
    raise
  else:
    session.close()


def serve(
    *,
    player: str,
    model: language_model.LanguageModel,
    agents: int = 4,
    ticks: int = 8,
    port: int = 8789,
    agent_prefab: str = 'esa',
) -> None:
  """Serve one game with a configured Concordia model until interrupted."""
  if ticks < 1:
    raise ValueError('--ticks must be positive.')
  if agent_prefab not in _PREFABS:
    raise ValueError(f'Unsupported agent prefab: {agent_prefab!r}')
  cast = residents(player, agents)
  human = cast[0]
  bio = f'{human.age} years old. {human.original_backstory} {human.personality}'
  session = human_player.Session(player, bio, memories=human.formative_memories)
  with tempfile.TemporaryDirectory() as directory:
    atlas = make_island_world.export_island_atlas(
        make_island_world.ATLAS_ID,
        directory,
        seed=flags.FLAGS['island_seed'].default,
    )
    server = play_server.create_server(session, pathlib.Path(atlas), port)
  with server:
    print(
        f'Play as {player}: http://127.0.0.1:{server.server_port}'
        f'{play_server.play_path(player)}',
        flush=True,
    )
    thread = threading.Thread(
        target=_simulate,
        args=(session, cast, model, ticks, agent_prefab),
        daemon=True,
    )
    thread.start()
    try:
      server.serve_forever()
    except KeyboardInterrupt:
      pass
    finally:
      session.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--player', required=True, help='Exact resident name.')
  parser.add_argument(
      '--agents', type=int, default=4, help='Residents including you.'
  )
  parser.add_argument(
      '--agent_prefab',
      choices=_PREFABS,
      default='esa',
      help='Resident decision architecture (default: esa).',
  )
  parser.add_argument('--ticks', type=int, default=8)
  parser.add_argument('--port', type=int, default=8789)
  parser.add_argument(
      '--api_type',
      choices=('google_aistudio', 'openai', 'ollama'),
      default='google_aistudio',
  )
  parser.add_argument('--model_name', required=True)
  args = parser.parse_args()
  key = None
  if args.api_type == 'google_aistudio':
    key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
    if not key:
      parser.error('Set GOOGLE_API_KEY or GEMINI_API_KEY for Google AI Studio.')
  elif args.api_type == 'openai':
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
      parser.error('Set OPENAI_API_KEY for OpenAI.')
  model = language_models.language_model_setup(
      api_type=args.api_type,
      model_name=args.model_name,
      api_key=key,
  )
  serve(
      player=args.player,
      model=model,
      agents=args.agents,
      agent_prefab=args.agent_prefab,
      ticks=args.ticks,
      port=args.port,
  )


if __name__ == '__main__':
  main()
