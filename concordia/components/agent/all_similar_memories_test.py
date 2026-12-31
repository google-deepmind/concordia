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

"""Tests logging through AllSimilarMemoriesWithoutPreAct."""

from collections.abc import Mapping
from typing import Any
import unittest

from concordia.agents import entity_agent
from concordia.agents import entity_agent_with_logging
from concordia.associative_memory import basic_associative_memory
from concordia.components.agent import all_similar_memories
from concordia.components.agent import concat
from concordia.components.agent import memory as memory_component
from concordia.language_model import no_language_model
from concordia.typing import entity
from concordia.typing import entity_component
import numpy as np


class _ContextAct(entity_component.ActingComponent):

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del action_spec
    return '|'.join(value for value in context.values() if value)

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


def _contexts(
    similar: entity_component.ContextComponent, dependent: bool = True
) -> dict[str, entity_component.ContextComponent]:
  bank = basic_associative_memory.AssociativeMemoryBank(
      sentence_embedder=lambda _: np.ones(3)
  )
  bank.add('Alice likes tea.')
  contexts: dict[str, entity_component.ContextComponent] = {
      '__memory__': memory_component.AssociativeMemory(bank),
      'similar': similar,
  }
  if dependent:
    contexts['display'] = concat.Concatenate(
        ['similar'], pre_act_label='Display'
    )
  return contexts


def _wrapped() -> all_similar_memories.AllSimilarMemoriesWithoutPreAct:
  return all_similar_memories.AllSimilarMemoriesWithoutPreAct(
      model=no_language_model.NoLanguageModel(), num_memories_to_retrieve=1
  )


class AllSimilarMemoriesLoggingTest(unittest.TestCase):

  def test_wrapped_logs_once_when_requested_by_dependency(self):
    agent = entity_agent_with_logging.EntityAgentWithLogging(
        'Alice', _ContextAct(), _contexts(_wrapped())
    )
    action = agent.act()
    self.assertIn('Alice likes tea.', action)
    self.assertEqual(
        agent.get_last_log()['similar']['Value'], 'Alice likes tea.'
    )
    self.assertEqual(len(agent.get_all_logs()['similar']), 1)

  def test_replacing_logging_channel_replaces_inner_callback(self):
    similar = _wrapped()
    first: list[Mapping[str, Any]] = []
    second: list[Mapping[str, Any]] = []
    similar.set_logging_channel(first.append)
    agent = entity_agent.EntityAgent('Alice', _ContextAct(), _contexts(similar))
    agent.act()
    self.assertEqual(len(first), 1)
    similar.set_logging_channel(second.append)
    agent.act()
    self.assertEqual(len(first), 1)
    self.assertEqual(len(second), 1)
    self.assertEqual(second[0]['Value'], 'Alice likes tea.')

  def test_unused_wrapper_remains_hidden_and_uncomputed(self):
    agent = entity_agent_with_logging.EntityAgentWithLogging(
        'Alice', _ContextAct(), _contexts(_wrapped(), dependent=False)
    )
    self.assertEqual(agent.act(), '')
    self.assertNotIn('similar', agent.get_last_log())

  def test_wrapped_delegates_get_entity(self):
    similar = _wrapped()
    with self.assertRaises(RuntimeError):
      similar.get_entity()
    agent = entity_agent.EntityAgent('Alice', _ContextAct(), _contexts(similar))
    self.assertIs(similar.get_entity(), agent)

  def test_wrapped_delegates_get_and_set_state(self):
    source = all_similar_memories.AllSimilarMemoriesWithoutPreAct(
        model=no_language_model.NoLanguageModel(),
        memory_component_key='__memory__',
        components=('display',),
        num_memories_to_retrieve=3,
        pre_act_label='Custom Similar',
    )
    source_agent = entity_agent.EntityAgent(
        'Alice', _ContextAct(), _contexts(source)
    )
    saved_state = source_agent.get_state()
    self.assertEqual(
        source.get_state(),
        {
            'memory_component_key': '__memory__',
            'components': ('display',),
            'num_memories_to_retrieve': 3,
            'pre_act_label': 'Custom Similar',
        },
    )

    restored = _wrapped()
    restored_agent = entity_agent.EntityAgent(
        'Alice', _ContextAct(), _contexts(restored)
    )
    restored_agent.set_state(saved_state)
    self.assertEqual(restored.get_state()['num_memories_to_retrieve'], 3)
    self.assertEqual(restored.get_state()['components'], ('display',))
    
if __name__ == '__main__':
  unittest.main()
