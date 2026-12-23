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

"""Tests for the observation components."""

from absl.testing import absltest
from concordia.agents import entity_agent
from concordia.components.agent import memory as memory_component
from concordia.components.agent import observation
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component


class _ContextAct(entity_component.ActingComponent):

  def __init__(self):
    self.contexts = {}

  def get_action_attempt(
      self,
      contexts: entity_component.ComponentContextMapping,
      action_spec: entity_lib.ActionSpec,
  ) -> str:
    del action_spec
    self.contexts = dict(contexts)
    return ''

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


class ObservationToMemoryTest(absltest.TestCase):

  def test_adds_observations_and_contributes_no_context(self):
    act = _ContextAct()
    memory = memory_component.ListMemory([])
    agent = entity_agent.EntityAgent(
        'Alice',
        act,
        {
            memory_component.DEFAULT_MEMORY_COMPONENT_KEY: memory,
            'observation_to_memory': observation.ObservationToMemory(),
        },
    )
    agent.observe('It is raining.')
    agent.act(entity_lib.free_action_spec(call_to_action='What next?'))
    self.assertEqual(act.contexts['observation_to_memory'], '')
    self.assertEqual(
        memory.retrieve_recent(1),
        [f'{observation.OBSERVATION_TAG} It is raining.'],
    )


if __name__ == '__main__':
  absltest.main()
