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

"""Tests for the game master working memory component."""

from typing import Any
import unittest

from concordia.agents import entity_agent
from concordia.components.agent import constant
from concordia.components.agent import memory as memory_component
from concordia.contrib.components.game_master import gm_working_memory
from concordia.language_model import no_language_model
from concordia.typing import entity
from concordia.typing import entity_component

_PREFIX = "Game Master's working memory: "
_LABEL = gm_working_memory.DEFAULT_PRE_ACT_LABEL


class _ScriptedModel(no_language_model.NoLanguageModel):
  """Returns a fixed narrative and records each prompt."""

  def __init__(self, text: str = 'Alice is waiting at the station.'):
    super().__init__()
    self._text = text
    self.prompts: list[str] = []

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    del kwargs
    self.prompts.append(prompt)
    return self._text


class _Act(entity_component.ActingComponent):
  """Returns the working memory component's context as the action."""

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del action_spec
    return context['working_memory']

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


def _agent(
    working_memory: gm_working_memory.GMWorkingMemory,
    memories: list[str],
) -> entity_agent.EntityAgent:
  return entity_agent.EntityAgent(
      'GM',
      _Act(),
      {
          memory_component.DEFAULT_MEMORY_COMPONENT_KEY: (
              memory_component.ListMemory(memories)
          ),
          'setting': constant.Constant(
              'A small town.', pre_act_label='Setting'
          ),
          'working_memory': working_memory,
      },
  )


def _working_memory(
    model: _ScriptedModel, **kwargs: Any
) -> gm_working_memory.GMWorkingMemory:
  kwargs.setdefault('verbose', False)
  return gm_working_memory.GMWorkingMemory(model=model, **kwargs)


class GMWorkingMemoryTest(unittest.TestCase):

  def test_returns_and_stores_the_prefixed_narrative(self):
    working_memory = _working_memory(_ScriptedModel())
    agent = _agent(working_memory, ['Alice arrived.'])
    narrative = f'{_PREFIX}Alice is waiting at the station.'
    self.assertEqual(agent.act(), f'{_LABEL}:\n{narrative}\n')
    self.assertEqual(working_memory.get_narrative(), narrative)

  def test_prompt_includes_components_and_recent_memories(self):
    model = _ScriptedModel()
    working_memory = _working_memory(model, components=['setting'])
    _agent(working_memory, ['Alice arrived.', 'Bob left.']).act()
    (prompt,) = model.prompts
    self.assertIn('Setting: A small town.', prompt)
    self.assertIn(
        'Recent memories (with timestamps):\nAlice arrived.\nBob left.', prompt
    )
    self.assertNotIn('Previous working memory', prompt)

  def test_only_the_most_recent_memories_are_used(self):
    model = _ScriptedModel()
    working_memory = _working_memory(model, num_memories_to_retrieve=1)
    _agent(working_memory, ['Alice arrived.', 'Bob left.']).act()
    self.assertNotIn('Alice arrived.', model.prompts[0])
    self.assertIn('Bob left.', model.prompts[0])

  def test_current_time_comes_from_the_latest_memory(self):
    cases = {
        '[2026-03-03 08:45] Alice arrived.': '2026-03-03 08:45',
        '[2026-03-03 08:45:30] Alice arrived.': '2026-03-03 08:45:30',
        'Bob left at 9:30 PM.': '9:30 PM',
        'On 2026-03-03 the market opened.': '2026-03-03',
        'Nothing happened.': 'Unknown (infer from context)',
    }
    for latest, expected in cases.items():
      with self.subTest(latest=latest):
        model = _ScriptedModel()
        memories = ['[1999-01-01 00:00] Old.', latest]
        _agent(_working_memory(model), memories).act()
        self.assertIn(f'Current time: {expected}\n', model.prompts[0])

  def test_current_time_is_unknown_without_memories(self):
    model = _ScriptedModel()
    _agent(_working_memory(model), []).act()
    self.assertIn('Current time: Unknown\n', model.prompts[0])

  def test_next_update_sees_the_previous_narrative(self):
    model = _ScriptedModel()
    agent = _agent(_working_memory(model), ['Alice arrived.'])
    agent.act()
    agent.act()
    self.assertIn(
        f'Previous working memory:\n{_PREFIX}Alice is waiting at the station.',
        model.prompts[1],
    )

  def test_state_round_trip(self):
    working_memory = _working_memory(_ScriptedModel())
    working_memory.set_state({'working_memory_narrative': 'Earlier story.'})
    self.assertEqual(working_memory.get_narrative(), 'Earlier story.')
    self.assertEqual(
        working_memory.get_state(),
        {'working_memory_narrative': 'Earlier story.'},
    )
    working_memory.set_state({})
    self.assertEqual(working_memory.get_narrative(), '')

  def test_restored_narrative_is_used_as_previous_memory(self):
    model = _ScriptedModel()
    working_memory = _working_memory(model)
    working_memory.set_state({'working_memory_narrative': 'Earlier story.'})
    _agent(working_memory, ['Alice arrived.']).act()
    self.assertIn('Previous working memory:\nEarlier story.', model.prompts[0])

  def test_logs_the_update(self):
    working_memory = _working_memory(_ScriptedModel())
    logs = []
    working_memory.set_logging_channel(logs.append)
    _agent(working_memory, ['Alice arrived.']).act()
    self.assertEqual(
        logs,
        [{
            'Key': _LABEL,
            'Summary': 'GM Working Memory update',
            'State': f'{_PREFIX}Alice is waiting at the station.',
        }],
    )


if __name__ == '__main__':
  unittest.main()
