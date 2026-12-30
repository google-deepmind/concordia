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

"""Tests for the formative memories initializer component."""

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from concordia.agents import entity_agent
from concordia.components.agent import memory as memory_component
from concordia.components.game_master import formative_memories_initializer
from concordia.components.game_master import make_observation
from concordia.components.game_master import next_game_master
from concordia.components.game_master import switch_act
from concordia.language_model import no_language_model
from concordia.typing import entity

_FIRST = 'When Alice was 5 years old, she fell.'
_SECOND = 'When Alice was 9 years old, she won.'


class _EpisodesModel(no_language_model.NoLanguageModel):
  """Returns fixed text when asked for formative episodes."""

  def __init__(self, episodes: str):
    super().__init__()
    self._episodes = episodes

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    del kwargs
    return self._episodes if 'invent formative episodes' in prompt else ''


class FormativeMemoriesInitializerTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('between', f'{_FIRST}\n***\n{_SECOND}'),
      ('trailing', f'{_FIRST}\n***\n{_SECOND}\n***\n'),
      ('leading', f'***\n{_FIRST}\n***\n{_SECOND}'),
      ('repeated', f'{_FIRST}\n***\n\n***\n{_SECOND}'),
  )
  def test_blank_episodes_are_not_remembered(self, episodes):
    model = _EpisodesModel(episodes)
    memory = memory_component.ListMemory([])
    observation = make_observation.MakeObservation(model, ['Alice'])
    initializer = formative_memories_initializer.FormativeMemoriesInitializer(
        model=model,
        next_game_master_name='main',
        player_names=['Alice'],
    )
    game_master = entity_agent.EntityAgent(
        'initializer',
        switch_act.SwitchAct(model, ['Alice']),
        {
            memory_component.DEFAULT_MEMORY_COMPONENT_KEY: memory,
            make_observation.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY: (
                observation
            ),
            next_game_master.DEFAULT_NEXT_GAME_MASTER_COMPONENT_KEY: (
                initializer
            ),
        },
    )
    game_master.act(
        entity.ActionSpec(
            call_to_action='Which game master is next?',
            output_type=entity.OutputType.NEXT_GAME_MASTER,
            options=('initializer', 'main'),
        )
    )
    self.assertEqual(
        observation.get_state()['queue'], {'Alice': [_FIRST, _SECOND]}
    )
    self.assertEqual(
        list(memory.get_all_memories_as_text()),
        [
            f'Alice remembers: "{_FIRST}"',
            f'Alice remembers: "{_SECOND}"',
        ],
    )


if __name__ == '__main__':
  absltest.main()
