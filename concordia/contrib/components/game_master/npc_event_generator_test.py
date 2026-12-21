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

"""Tests for the NPC event generator component."""

import datetime
import types
from typing import Any
import unittest
from unittest import mock

from concordia.agents import entity_agent
from concordia.contrib.components.game_master import npc_event_generator
from concordia.language_model import no_language_model
from concordia.typing import entity
from concordia.typing import entity_component

_NOW = datetime.datetime(2026, 3, 3, 8, 45)
_TIMESTAMP = '[March 03, 2026, 08:45 AM]'


class _ScriptedModel(no_language_model.NoLanguageModel):
  """Returns a fixed text and records each prompt."""

  def __init__(self, text: str):
    super().__init__()
    self._text = text
    self.prompts: list[str] = []

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    del kwargs
    self.prompts.append(prompt)
    return self._text


class _Act(entity_component.ActingComponent):
  """Returns the event component's context as the action."""

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del action_spec
    return context['event']

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


def _clock() -> Any:
  return types.SimpleNamespace(
      _game_clock=types.SimpleNamespace(now=lambda: _NOW)
  )


def _act(model: _ScriptedModel, roll: float, probability: float = 0.5) -> str:
  component = npc_event_generator.NpcEventGenerator(
      model=model,
      clock=_clock(),
      scenario_context='a small coffee shop',
      event_probability=probability,
      pre_act_label='Ambient Event',
  )
  agent = entity_agent.EntityAgent('GM', _Act(), {'event': component})
  with mock.patch.object(
      npc_event_generator.random, 'random', return_value=roll
  ):
    return agent.act()


class NpcEventGeneratorTest(unittest.TestCase):

  def test_no_event_and_no_model_call_when_roll_is_above_probability(self):
    model = _ScriptedModel('A phone rings.')
    self.assertEqual(_act(model, roll=0.9), 'Ambient Event:\n\n')
    self.assertEqual(model.prompts, [])

  def test_event_is_timestamped_and_labelled(self):
    model = _ScriptedModel('A phone rings behind the counter.')
    self.assertEqual(
        _act(model, roll=0.1),
        'Ambient Event:\n'
        f'{_TIMESTAMP} [EVENT] A phone rings behind the counter.\n',
    )

  def test_prompt_includes_time_and_scenario(self):
    model = _ScriptedModel('A phone rings.')
    _act(model, roll=0.1)
    self.assertEqual(len(model.prompts), 1)
    prompt = model.prompts[0]
    self.assertIn('Tuesday, March 03, 2026 at 08:45 AM', prompt)
    self.assertIn('a small coffee shop', prompt)

  def test_only_the_first_line_is_kept_and_a_period_is_added(self):
    model = _ScriptedModel('  A dog barks outside  \nSecond line.')
    self.assertIn(
        f'{_TIMESTAMP} [EVENT] A dog barks outside.', _act(model, roll=0.1)
    )

  def test_event_prefix_from_the_model_is_removed(self):
    model = _ScriptedModel('[EVENT] A customer asks for directions.')
    self.assertIn(
        f'{_TIMESTAMP} [EVENT] A customer asks for directions.',
        _act(model, roll=0.1),
    )

  def test_empty_or_blank_model_output_gives_no_event(self):
    for text in ('', '   \nA second line.'):
      with self.subTest(text=text):
        self.assertEqual(
            _act(_ScriptedModel(text), roll=0.1), 'Ambient Event:\n\n'
        )


if __name__ == '__main__':
  unittest.main()
