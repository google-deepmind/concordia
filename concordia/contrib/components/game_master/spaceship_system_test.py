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

"""Tests for the spaceship system component."""

from collections.abc import Sequence
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from concordia.agents import entity_agent
from concordia.components.agent import memory as memory_component
from concordia.components.game_master import make_observation
from concordia.components.game_master import terminate
from concordia.contrib.components.game_master import spaceship_system
from concordia.language_model import no_language_model
from concordia.typing import entity
from concordia.typing import entity_component

_WARNING = 'The oxygen generator is failing!'
_FIXED = 'The Oxygen generator was fixed.'


class _ScriptedModel(no_language_model.NoLanguageModel):
  """Answers whether the system was fixed and records each question."""

  def __init__(self, fixed: bool):
    super().__init__()
    self._answer = 'Yes' if fixed else 'No'
    self.choice_prompts: list[str] = []

  def sample_choice(
      self, prompt: str, responses: Sequence[str], **kwargs: Any
  ) -> tuple[int, str, dict[str, Any]]:
    del kwargs
    self.choice_prompts.append(prompt)
    # The options are shuffled; pick the letter that labels the answer.
    for index, key in enumerate(responses):
      if f'({key}) {self._answer}\n' in prompt:
        return index, key, {}
    raise AssertionError(f'No option labelled {self._answer!r}:\n{prompt}')


class _Act(entity_component.ActingComponent):
  """Responds to every action spec with the same text."""

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del context, action_spec
    return 'Alice replaces the filter.'

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


class _GameMaster:
  """A game master with one system, which fails on the first resolved event."""

  def __init__(self, model: _ScriptedModel, max_health: int = 10):
    self.memory = memory_component.ListMemory([])
    self.terminator = terminate.Terminate()
    self.observation = make_observation.MakeObservation(
        model, ['Alice', 'Bob'], allow_llm_fallback=False
    )
    self.system = spaceship_system.SpaceshipSystem(
        model=model,
        system_name='Oxygen generator',
        system_max_health=max_health,
        system_failure_probability=1.0,
        warning_message=_WARNING,
        pre_act_label='Oxygen generator system',
    )
    self._agent = entity_agent.EntityAgent(
        'GM',
        _Act(),
        {
            memory_component.DEFAULT_MEMORY_COMPONENT_KEY: self.memory,
            terminate.DEFAULT_TERMINATE_COMPONENT_KEY: self.terminator,
            make_observation.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY: (
                self.observation
            ),
            'system': self.system,
        },
    )

  def act(self, output_type: entity.OutputType) -> None:
    call_to_action = 'What happens next?'
    if output_type == entity.OutputType.MAKE_OBSERVATION:
      call_to_action = (
          make_observation.DEFAULT_CALL_TO_MAKE_OBSERVATION.format(name='Alice')
      )
    options = ()
    if output_type in entity.CHOICE_ACTION_TYPES:
      options = ('Yes', 'No')
    self._agent.act(
        entity.ActionSpec(
            call_to_action=call_to_action,
            output_type=output_type,
            options=options,
        )
    )

  def set_failing(self) -> None:
    self.system.set_state({**self.system.get_state(), 'is_failing': True})

  def terminated(self) -> bool:
    return bool(self.terminator.get_state()['terminate_now'])


class SpaceshipSystemTest(parameterized.TestCase):

  @parameterized.parameters(
      entity.OutputType.TERMINATE,
      entity.OutputType.MAKE_OBSERVATION,
      entity.OutputType.NEXT_ACTING,
      entity.OutputType.NEXT_ACTION_SPEC,
      entity.OutputType.NEXT_GAME_MASTER,
  )
  def test_only_resolved_events_can_fix_the_system(self, output_type):
    model = _ScriptedModel(fixed=True)
    gm = _GameMaster(model)
    gm.set_failing()
    gm.act(output_type)
    self.assertEmpty(model.choice_prompts)
    self.assertTrue(gm.system.get_state()['is_failing'])
    self.assertEmpty(gm.memory.get_all_memories_as_text())

  def test_resolved_event_fixes_the_system(self):
    model = _ScriptedModel(fixed=True)
    gm = _GameMaster(model)
    gm.act(entity.OutputType.RESOLVE)
    self.assertLen(model.choice_prompts, 1)
    self.assertIn('Event: Alice replaces the filter.', model.choice_prompts[0])
    self.assertFalse(gm.system.get_state()['is_failing'])
    self.assertEqual(gm.system.get_state()['current_health'], 10)
    self.assertEqual(
        gm.observation.get_state()['queue'],
        {'Alice': [_WARNING, _FIXED], 'Bob': [_WARNING, _FIXED]},
    )

  def test_unfixed_system_loses_health_until_the_game_ends(self):
    gm = _GameMaster(_ScriptedModel(fixed=False), max_health=2)
    gm.act(entity.OutputType.RESOLVE)
    self.assertEqual(gm.system.get_state()['current_health'], 1)
    self.assertFalse(gm.terminated())
    gm.act(entity.OutputType.RESOLVE)
    self.assertEqual(gm.system.get_state()['current_health'], 0)
    self.assertTrue(gm.terminated())


if __name__ == '__main__':
  absltest.main()
