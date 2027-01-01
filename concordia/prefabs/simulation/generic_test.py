# Copyright 2025 DeepMind Technologies Limited.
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

"""Tests for the generic simulation."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.components.game_master import make_observation
from concordia.language_model import no_language_model
from concordia.prefabs.entity import puppet
from concordia.prefabs.game_master import dialogic_and_dramaturgic
from concordia.prefabs.game_master import game_theoretic_and_dramaturgic
from concordia.prefabs.simulation import generic
from concordia.typing import entity as entity_lib
from concordia.typing import prefab as prefab_lib
from concordia.typing import scene as scene_lib
import numpy as np

_CONVERSATION_RULES = 'conversation rules'
_DECISION_RULES = 'decision rules'


def _make_simulation(**game_master_params) -> generic.Simulation:
  """Alice speaks, then decides, then speaks again."""
  speech = scene_lib.SceneTypeSpec(
      name='conversation',
      game_master_name=_CONVERSATION_RULES,
      action_spec=entity_lib.free_action_spec(call_to_action='Speak.'),
  )
  decision = scene_lib.SceneTypeSpec(
      name='decision',
      game_master_name=_DECISION_RULES,
      action_spec=entity_lib.choice_action_spec(
          call_to_action='Choose.', options=('cooperate', 'defect')
      ),
  )
  scenes = [
      scene_lib.SceneSpec(
          scene_type=scene_type,
          participants=['Alice'],
          num_rounds=1,
          premise={'Alice': [f'Premise {i}.']},
      )
      for i, scene_type in enumerate([speech, decision, speech], start=1)
  ]
  return generic.Simulation(
      config=prefab_lib.Config(
          prefabs={
              'player': puppet.Entity(),
              'conversation': dialogic_and_dramaturgic.GameMaster(),
              'decision': game_theoretic_and_dramaturgic.GameMaster(),
          },
          instances=[
              prefab_lib.InstanceConfig(
                  prefab='player',
                  role=prefab_lib.Role.ENTITY,
                  params={
                      'name': 'Alice',
                      'fixed_responses': {
                          'Speak.': 'Hello.',
                          'Choose.': 'cooperate',
                      },
                  },
              ),
              prefab_lib.InstanceConfig(
                  prefab='conversation',
                  role=prefab_lib.Role.GAME_MASTER,
                  params={
                      'name': _CONVERSATION_RULES,
                      'scenes': scenes,
                      'allow_llm_fallback': False,
                      **game_master_params,
                  },
              ),
              prefab_lib.InstanceConfig(
                  prefab='decision',
                  role=prefab_lib.Role.GAME_MASTER,
                  params={
                      'name': _DECISION_RULES,
                      'scenes': scenes,
                      'action_to_scores': lambda _: {'Alice': 1.0},
                      'scores_to_observation': lambda scores: {
                          'Alice': f"Alice has {scores['Alice']} points."
                      },
                      **game_master_params,
                  },
              ),
          ],
      ),
      model=no_language_model.NoLanguageModel(),
      embedder=lambda _: np.ones(3),
  )


def _play_and_get_observations(sim: generic.Simulation) -> list[list[str]]:
  """Returns what the player observed before each of its actions."""
  player = sim.get_entities()[0]
  with mock.patch.object(player, 'observe', wraps=player.observe) as observe:
    sim.play()
  return [
      [text.strip() for text in call.args[0].split('\n\n\n') if text.strip()]
      for call in observe.call_args_list
  ]


class GenericSimulationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('not_given', {}), ('prefab_default', {'external_queue': None})
  )
  def test_delivers_observations_when_the_game_master_changes(self, params):
    self.assertEqual(
        _play_and_get_observations(_make_simulation(**params)),
        [
            ['Premise 1.'],
            ['Event: Alice: Hello.', 'Premise 2.'],
            ['Alice has 1.0 points.', 'Premise 3.'],
        ],
    )

  def test_uses_the_observation_queue_given_in_the_params(self):
    queue = make_observation.ObservationQueue()
    queue.add('Alice', 'A bell rings.', ['Alice'])
    sim = _make_simulation(external_queue=queue)
    self.assertEqual(
        _play_and_get_observations(sim)[0], ['A bell rings.', 'Premise 1.']
    )


if __name__ == '__main__':
  absltest.main()
