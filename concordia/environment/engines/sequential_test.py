# Copyright 2023 DeepMind Technologies Limited.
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

"""Tests for sequential (turn-based) simulation."""

import functools
import threading
from typing import override
from unittest import mock

from absl.testing import absltest
from concordia.agents import entity_agent_with_logging
from concordia.environment import engine as engine_lib
from concordia.environment.engines import sequential
from concordia.typing import entity as entity_lib


_ENTITY_NAMES = ('entity_0', 'entity_1')


class MockEntity(entity_agent_with_logging.EntityAgentWithLogging):
  """Mock entity."""

  def __init__(self, name: str) -> None:
    self._name = name

  @functools.cached_property
  @override
  def name(self) -> str:
    """The name of the entity."""
    return self._name

  @override
  def observe(self, observation: str) -> None:
    pass

  @override
  def act(
      self,
      action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
  ) -> str:
    """Always return the first entity name."""
    if action_spec.output_type in entity_lib.FREE_ACTION_TYPES:
      return _ENTITY_NAMES[0]
    elif action_spec.output_type in entity_lib.CHOICE_ACTION_TYPES:
      return action_spec.options[0]
    else:
      raise ValueError(f'Unsupported output type: {action_spec.output_type}')


class SynchronousTest(absltest.TestCase):

  def test_run_loop(self):
    env = sequential.Sequential()
    game_master = MockEntity(name='game_master')
    entities = [
        MockEntity(name=_ENTITY_NAMES[0]),
        MockEntity(name=_ENTITY_NAMES[1]),
    ]
    env.run_loop(
        game_masters=[game_master],
        entities=entities,
        max_steps=2,
    )

  def test_concurrent_observation_logs_are_attributed_to_the_correct_entity(self):
    env = sequential.Sequential()
    alice = mock.create_autospec(entity_lib.Entity, instance=True)
    alice.name = 'Alice'
    alice.act.return_value = 'waits'
    bob = mock.create_autospec(entity_lib.Entity, instance=True)
    bob.name = 'Bob'
    game_master = mock.create_autospec(
        entity_lib.EntityWithLogging, instance=True
    )
    game_master.name = 'GM'
    reading_alice_log = threading.Event()
    reached_bob_observation = threading.Event()
    last_observation = ''

    def act(action_spec: entity_lib.ActionSpec) -> str:
      nonlocal last_observation
      match action_spec.output_type:
        case entity_lib.OutputType.TERMINATE:
          return entity_lib.BINARY_OPTIONS['negative']
        case entity_lib.OutputType.MAKE_OBSERVATION:
          last_observation = action_spec.call_to_action
          if 'Bob' in last_observation:
            reached_bob_observation.set()
          return last_observation
        case entity_lib.OutputType.NEXT_ACTING:
          return alice.name
        case entity_lib.OutputType.NEXT_ACTION_SPEC:
          return engine_lib.action_spec_to_string(
              entity_lib.DEFAULT_ACTION_SPEC
          )
        case entity_lib.OutputType.RESOLVE:
          return 'Alice waits.'
        case _:
          raise AssertionError(f'Unexpected action spec: {action_spec}')

    def get_last_log():
      if 'Alice' in last_observation and not reading_alice_log.is_set():
        reading_alice_log.set()
        reached_bob_observation.wait(timeout=0.5)
      return {
          'observation': {'Key': 'Observation', 'Value': last_observation},
          'context': {'Key': 'Context', 'Value': 'The nearest room'},
      }

    game_master.act.side_effect = act
    game_master.get_last_log.side_effect = get_last_log
    run_tasks = sequential.concurrency.run_tasks

    def run_observation_tasks(tasks):
      def observe_bob_after_alice_asks_for_the_log():
        self.assertTrue(reading_alice_log.wait(timeout=5))
        tasks['Bob']()

      return run_tasks({
          'Alice': tasks['Alice'],
          'Bob': observe_bob_after_alice_asks_for_the_log,
      })

    log = []
    with mock.patch.object(
        sequential.concurrency, 'run_tasks', side_effect=run_observation_tasks
    ):
      env.run_loop(
          game_masters=[game_master], entities=[alice, bob], max_steps=1, log=log
      )

    observations = log[0]['GM']['make_observation']
    self.assertIn('Alice', observations['Alice']['observation']['Value'])
    self.assertIn('Bob', observations['Bob']['observation']['Value'])


if __name__ == '__main__':
  absltest.main()
