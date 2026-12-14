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

"""Tests for the ADHD topic-drift component."""

import unittest

from concordia.agents import entity_agent
from concordia.contrib.components.agent import adhd_topic_drift
from concordia.typing import entity
from concordia.typing import entity_component


class _Act(entity_component.ActingComponent):
  """Records the context the drift component contributes on each step."""

  def __init__(self):
    self.contexts: list[str] = []

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del action_spec
    self.contexts.append(context['drift'])
    return ''

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


def _agent(
    drift: adhd_topic_drift.AdhdTopicDrift,
) -> tuple[entity_agent.EntityAgent, _Act]:
  policy = _Act()
  agent = entity_agent.EntityAgent('Alice', policy, {'drift': drift})
  return agent, policy


class AdhdTopicDriftTest(unittest.TestCase):

  def test_instruction_appears_only_every_period_steps(self):
    agent, policy = _agent(adhd_topic_drift.AdhdTopicDrift(period=3))
    for _ in range(6):
      agent.act()
    active = [bool(context) for context in policy.contexts]
    self.assertEqual(active, [False, False, True, False, False, True])

  def test_instruction_names_the_entity_and_uses_the_label(self):
    drift = adhd_topic_drift.AdhdTopicDrift(period=1, pre_act_label='Drift')
    agent, policy = _agent(drift)
    agent.act()
    self.assertTrue(policy.contexts[0].startswith('Drift:\n'))
    self.assertIn('Alice MUST abruptly change the subject', policy.contexts[0])

  def test_inactive_step_contributes_nothing(self):
    agent, policy = _agent(adhd_topic_drift.AdhdTopicDrift(period=2))
    agent.act()
    self.assertEqual(policy.contexts, [''])

  def test_state_round_trip_keeps_the_step_count(self):
    original = adhd_topic_drift.AdhdTopicDrift(period=3)
    agent, _ = _agent(original)
    agent.act()
    agent.act()
    state = original.get_state()
    self.assertEqual(state, {'step_count': 2, 'period': 3})

    restored = adhd_topic_drift.AdhdTopicDrift(period=10)
    restored_agent, policy = _agent(restored)
    restored.set_state(state)
    restored_agent.act()
    self.assertTrue(policy.contexts[0])

  def test_set_state_ignores_missing_keys(self):
    drift = adhd_topic_drift.AdhdTopicDrift(period=5)
    drift.set_state({})
    self.assertEqual(drift.get_state(), {'step_count': 0, 'period': 5})


if __name__ == '__main__':
  unittest.main()
