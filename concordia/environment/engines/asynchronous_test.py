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

"""Tests for asynchronous engine."""

import functools
import json
import threading
import time
from typing import override
from unittest import mock

from absl.testing import absltest
from concordia.agents import entity_agent_with_logging
from concordia.environment.engines import asynchronous
from concordia.typing import entity as entity_lib
from concordia.utils import async_measurements as async_measurements_lib

_ENTITY_NAMES = ('entity_0', 'entity_1')

_DEFAULT_ACTION_SPEC_JSON = json.dumps({
    'call_to_action': 'What do you do?',
    'output_type': 'free',
    'options': [],
    'tag': None,
})


class MockEntity(entity_agent_with_logging.EntityAgentWithLogging):

  def __init__(self, name: str) -> None:
    self._name = name
    self._observations = []
    self._act_count = 0
    self._component_logging = async_measurements_lib.ReactiveMeasurements()

  @functools.cached_property
  @override
  def name(self) -> str:
    return self._name

  @override
  def observe(self, observation: str) -> None:
    self._observations.append(observation)

  def get_last_log(self) -> dict[str, str | dict[str, str]]:
    return {'LastNObservations': {'Summary': str(self._observations[-1:])}}

  @override
  def act(
      self,
      action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
  ) -> str:
    self._act_count += 1
    if action_spec.output_type == entity_lib.OutputType.NEXT_ACTION_SPEC:
      return _DEFAULT_ACTION_SPEC_JSON
    elif action_spec.output_type == entity_lib.OutputType.TERMINATE:
      return entity_lib.BINARY_OPTIONS['negative']
    elif action_spec.output_type in entity_lib.FREE_ACTION_TYPES:
      return _ENTITY_NAMES[0]
    elif action_spec.output_type in entity_lib.CHOICE_ACTION_TYPES:
      return action_spec.options[0]
    else:
      raise ValueError(f'Unsupported output type: {action_spec.output_type}')


class SelectiveGMEntity(entity_agent_with_logging.EntityAgentWithLogging):
  """A GM mock that only returns specific entities from next_acting."""

  def __init__(self, name: str, eligible_names: list[str]) -> None:
    self._name = name
    self._eligible_names = list(eligible_names)
    self._lock = threading.Lock()
    self._last_observation_target: str | None = None
    self._component_logging = async_measurements_lib.ReactiveMeasurements()

  @functools.cached_property
  @override
  def name(self) -> str:
    return self._name

  def set_eligible(self, names: list[str]) -> None:
    with self._lock:
      self._eligible_names = list(names)

  @override
  def observe(self, observation: str) -> None:
    pass

  def get_last_log(self) -> dict[str, str | dict[str, str]]:
    with self._lock:
      return {
          '__make_observation__': {
              'Summary': f'Observation for {self._last_observation_target}'
          }
      }

  @override
  def act(
      self,
      action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
  ) -> str:
    if action_spec.output_type == entity_lib.OutputType.NEXT_ACTION_SPEC:
      return _DEFAULT_ACTION_SPEC_JSON
    elif action_spec.output_type == entity_lib.OutputType.TERMINATE:
      return entity_lib.BINARY_OPTIONS['negative']
    elif action_spec.output_type == entity_lib.OutputType.NEXT_ACTING:
      with self._lock:
        return ', '.join(self._eligible_names)
    elif action_spec.output_type == entity_lib.OutputType.MAKE_OBSERVATION:
      with self._lock:
        self._last_observation_target = action_spec.call_to_action.split()[-1]
      return f'You see {self._last_observation_target}'
    elif action_spec.output_type in entity_lib.FREE_ACTION_TYPES:
      return _ENTITY_NAMES[0]
    elif action_spec.output_type in entity_lib.CHOICE_ACTION_TYPES:
      return action_spec.options[0]
    else:
      raise ValueError(f'Unsupported output type: {action_spec.output_type}')


class FailsOnSecondActEntity(MockEntity):
  """Acts once, then raises like a failing model call."""

  @override
  def act(
      self,
      action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
  ) -> str:
    if self._act_count >= 1:
      raise RuntimeError('model API error')
    return super().act(action_spec)


class AsynchronousTest(absltest.TestCase):

  def test_run_loop(self):
    env = asynchronous.Asynchronous()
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

  def test_next_acting_only_queries_for_passed_entities(self):
    env = asynchronous.Asynchronous()
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=list(_ENTITY_NAMES)
    )
    entity_0 = MockEntity(name=_ENTITY_NAMES[0])

    acting, specs = env.next_acting(gm, [entity_0])

    self.assertLen(acting, 1)
    self.assertEqual(acting[0].name, _ENTITY_NAMES[0])
    self.assertLen(specs, 1)

  def test_next_acting_returns_empty_when_entity_not_eligible(self):
    env = asynchronous.Asynchronous()
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[1]]
    )
    entity_0 = MockEntity(name=_ENTITY_NAMES[0])

    acting, specs = env.next_acting(gm, [entity_0])

    self.assertEmpty(acting)
    self.assertEmpty(specs)

  def test_next_acting_returns_all_when_all_passed(self):
    env = asynchronous.Asynchronous()
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=list(_ENTITY_NAMES)
    )
    entities = [
        MockEntity(name=_ENTITY_NAMES[0]),
        MockEntity(name=_ENTITY_NAMES[1]),
    ]

    acting, specs = env.next_acting(gm, entities)

    self.assertLen(acting, 2)
    self.assertLen(specs, 2)

  def test_entity_loop_skips_when_not_eligible(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[1]]
    )
    entity_0 = MockEntity(name=_ENTITY_NAMES[0])

    terminate_event = threading.Event()
    env._entity_loop(
        entity=entity_0,
        game_master=gm,
        max_steps=3,
        verbose=False,
        terminate_event=terminate_event,
    )

    self.assertEqual(entity_0._act_count, 0)

  def test_entity_loop_acts_when_eligible(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=list(_ENTITY_NAMES)
    )
    entity_0 = MockEntity(name=_ENTITY_NAMES[0])

    terminate_event = threading.Event()
    env._entity_loop(
        entity=entity_0,
        game_master=gm,
        max_steps=3,
        verbose=False,
        terminate_event=terminate_event,
    )

    self.assertEqual(entity_0._act_count, 3)

  def test_run_loop_banned_entity_does_not_act(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[0]]
    )
    entity_0 = MockEntity(name=_ENTITY_NAMES[0])
    entity_1 = MockEntity(name=_ENTITY_NAMES[1])

    env.run_loop(
        game_masters=[gm],
        entities=[entity_0, entity_1],
        max_steps=2,
    )

    self.assertEqual(entity_0._act_count, 2)
    self.assertEqual(entity_1._act_count, 0)

  def test_run_loop_unban_entity_mid_simulation(self):
    env = asynchronous.Asynchronous(sleep_time=0.01)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[0]]
    )
    entity_0 = MockEntity(name=_ENTITY_NAMES[0])
    entity_1 = MockEntity(name=_ENTITY_NAMES[1])

    original_entity_loop = env._entity_loop

    def patched_entity_loop(**kwargs):
      entity = kwargs['entity']
      if entity.name == _ENTITY_NAMES[0]:
        original_entity_loop(**kwargs)
        gm.set_eligible(list(_ENTITY_NAMES))
      else:
        original_entity_loop(**kwargs)

    with mock.patch.object(
        env, '_entity_loop', side_effect=patched_entity_loop
    ):
      env.run_loop(
          game_masters=[gm],
          entities=[entity_0, entity_1],
          max_steps=3,
      )

    self.assertGreater(entity_0._act_count, 0)
    self.assertGreater(entity_1._act_count, 0)

  def test_gm_log_lock_prevents_race_condition(self):
    """Verify each thread's log entry is associated with its correct thread."""
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=list(_ENTITY_NAMES)
    )
    entities = [MockEntity(name=n) for n in _ENTITY_NAMES]

    log = []
    env.run_loop(
        game_masters=[gm],
        entities=entities,
        max_steps=2,
        log=log,
    )

    self.assertNotEmpty(log)
    threads_logged = set()
    for entry in log:
      thread = entry.get('thread')
      if thread:
        threads_logged.add(thread)
        entity_key = f'Entity [{thread}]'
        self.assertIn(
            entity_key,
            entry,
            f'Log entry for thread {thread} should have key {entity_key}',
        )

  def test_multi_game_master_switching(self):
    """Verify that the async engine switches GMs during the entity loop."""
    env = asynchronous.Asynchronous(sleep_time=0.0)

    class SwitchingGM(MockEntity):

      def __init__(self, name: str, next_gm_name: str | None = None) -> None:
        super().__init__(name=name)
        self._next_gm_name = next_gm_name
        self._lock = threading.Lock()

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        with self._lock:
          self._act_count += 1
        if action_spec.output_type == entity_lib.OutputType.NEXT_GAME_MASTER:
          return self._next_gm_name or self.name
        elif action_spec.output_type == entity_lib.OutputType.NEXT_ACTING:
          return ', '.join(_ENTITY_NAMES)
        elif action_spec.output_type == entity_lib.OutputType.MAKE_OBSERVATION:
          return f'From {self.name}'
        return super().act(action_spec)

    gm_1 = SwitchingGM(name='gm_1', next_gm_name='gm_2')
    gm_2 = SwitchingGM(name='gm_2', next_gm_name='gm_2')
    entities = [MockEntity(name=n) for n in _ENTITY_NAMES]

    env.run_loop(
        game_masters=[gm_1, gm_2],
        entities=entities,
        max_steps=3,
    )

    # gm_1 should have run and then switched to gm_2
    self.assertGreater(gm_1._act_count, 0)
    self.assertGreater(gm_2._act_count, 0)

  def test_entity_exception_signals_peer_threads_to_stop(self):
    """Verify an exception in one entity thread wakes and stops peer threads."""
    env = asynchronous.Asynchronous(sleep_time=5.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[0]]
    )

    class FailingEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        raise RuntimeError('Simulated entity failure')

    failing_entity = FailingEntity(name=_ENTITY_NAMES[0])
    sleeping_peer = MockEntity(name=_ENTITY_NAMES[1])

    with self.assertRaisesRegex(RuntimeError, 'Simulated entity failure'):
      env.run_loop(
          game_masters=[gm],
          entities=[failing_entity, sleeping_peer],
          max_steps=100,
      )

  def test_entity_joining_during_run_gets_its_own_loop(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[*_ENTITY_NAMES, 'newcomer']
    )
    entities = [MockEntity(name=_ENTITY_NAMES[0])]
    newcomer = MockEntity(name='newcomer')

    def step_callback(data):
      if data.acting_entity == _ENTITY_NAMES[0] and newcomer not in entities:
        entities.append(newcomer)  # As a PlayerRoster does when one joins.

    env.run_loop(
        game_masters=[gm],
        entities=entities,
        max_steps=3,
        step_callback=step_callback,
    )

    self.assertEqual(entities[0]._act_count, 3)
    self.assertEqual(newcomer._act_count, 3)

  def test_entity_leaving_during_run_ends_its_loop(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=list(_ENTITY_NAMES)
    )
    staying, leaving = (MockEntity(name=n) for n in _ENTITY_NAMES)
    entities = [staying, leaving]

    def step_callback(data):
      if data.acting_entity == leaving.name and leaving in entities:
        entities.remove(leaving)  # As a PlayerRoster does when one leaves.

    env.run_loop(
        game_masters=[gm],
        entities=entities,
        max_steps=5,
        step_callback=step_callback,
    )

    self.assertEqual(leaving._act_count, 1)
    self.assertEqual(staying._act_count, 5)

  def test_checkpoints_continue_after_the_first_entity_leaves(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=list(_ENTITY_NAMES)
    )
    first_left = threading.Event()
    loop_owner = {}  # The entity whose loop runs on each thread.

    class RecordingEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        loop_owner[threading.get_ident()] = self.name
        return super().act(action_spec)

    class WaitingEntity(RecordingEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        if self._act_count >= 1:
          first_left.wait(timeout=5.0)
        return super().act(action_spec)

    first = RecordingEntity(name=_ENTITY_NAMES[0])
    second = WaitingEntity(name=_ENTITY_NAMES[1])
    entities = [first, second]
    checkpoints = []

    def step_callback(data):
      if data.acting_entity == first.name and first in entities:
        entities.remove(first)
        first_left.set()

    env.run_loop(
        game_masters=[gm],
        entities=entities,
        max_steps=4,
        step_callback=step_callback,
        checkpoint_callback=lambda step: checkpoints.append(
            (step, loop_owner.get(threading.get_ident()))
        ),
    )

    self.assertEqual(first._act_count, 1)
    self.assertEqual(second._act_count, 4)
    steps = [step for step, _ in checkpoints]
    self.assertEqual(steps, sorted(set(steps)))  # Rising, each step once.
    self.assertEqual(checkpoints[0][1], first.name)
    self.assertEqual(checkpoints[-1][1], second.name)
    self.assertGreaterEqual(len(checkpoints), 4)

  def test_without_joining_or_leaving_the_first_entity_checkpoints(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=list(_ENTITY_NAMES)
    )

    loop_owner = {}  # The entity whose loop runs on each thread.

    class RecordingEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        loop_owner[threading.get_ident()] = self.name
        return super().act(action_spec)

    class SlowEntity(RecordingEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        time.sleep(0.01)
        return super().act(action_spec)

    slow = SlowEntity(name=_ENTITY_NAMES[0])
    fast = RecordingEntity(name=_ENTITY_NAMES[1])
    checkpoints = []

    env.run_loop(
        game_masters=[gm],
        entities=[slow, fast],
        max_steps=5,
        checkpoint_callback=lambda step: checkpoints.append(
            (step, loop_owner.get(threading.get_ident()))
        ),
    )

    self.assertEqual(
        checkpoints, [(i, slow.name) for i in range(1, 6)]
    )

  def test_an_error_in_one_loop_stops_the_run(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[0], 'failing']
    )

    class FailingEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        raise RuntimeError('broken entity')

    entities = [MockEntity(name=_ENTITY_NAMES[0]), FailingEntity('failing')]

    with self.assertRaisesRegex(RuntimeError, 'broken entity'):
      env.run_loop(game_masters=[gm], entities=entities, max_steps=1000)

  def test_paused_entity_loop_wakes_and_exits_when_sibling_raises(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[0], 'failing']
    )
    both_in_act = threading.Barrier(2, timeout=5.0)
    paused_thread_holder: list[threading.Thread] = []

    class SiblingEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        if self._act_count == 0:
          paused_thread_holder.append(threading.current_thread())
          both_in_act.wait()
        return super().act(action_spec)

    class FailingAfterPauseEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        del action_spec
        both_in_act.wait()
        env.pause()
        # Let SiblingEntity finish step 0 and park on _pause_event in step 1.
        time.sleep(0.05)
        raise RuntimeError('sibling crashed while paused')

    entities = [
        SiblingEntity(name=_ENTITY_NAMES[0]),
        FailingAfterPauseEntity('failing'),
    ]

    with self.assertRaisesRegex(RuntimeError, 'sibling crashed while paused'):
      env.run_loop(game_masters=[gm], entities=entities, max_steps=10)

    self.assertTrue(env._pause_event.is_set())
    self.assertLen(paused_thread_holder, 1)
    paused_thread_holder[0].join(timeout=2.0)
    self.assertFalse(paused_thread_holder[0].is_alive())

  def test_paused_entity_loop_exits_when_removed_from_entities(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[0]]
    )
    entity = MockEntity(name=_ENTITY_NAMES[0])
    entities = [entity]
    env.pause()

    runner = threading.Thread(
        target=env.run_loop,
        kwargs={'game_masters': [gm], 'entities': entities, 'max_steps': 5},
        daemon=True,
    )
    runner.start()
    time.sleep(0.08)
    entities.remove(entity)
    runner.join(timeout=2.0)

    self.assertFalse(runner.is_alive())
    self.assertEqual(entity._act_count, 0)

  def test_first_entity_checkpoints_while_it_is_idle(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[1]]
    )
    idle = MockEntity(name=_ENTITY_NAMES[0])
    busy = MockEntity(name=_ENTITY_NAMES[1])
    checkpoints = []

    env.run_loop(
        game_masters=[gm],
        entities=[idle, busy],
        max_steps=3,
        checkpoint_callback=checkpoints.append,
    )

    self.assertEqual(idle._act_count, 0)
    self.assertEqual(busy._act_count, 3)
    self.assertEqual(checkpoints, [1, 2, 3])

  def test_completed_steps_are_logged_when_the_run_raises(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=[_ENTITY_NAMES[0]]
    )
    log = []

    with self.assertRaisesRegex(RuntimeError, 'model API error'):
      env.run_loop(
          game_masters=[gm],
          entities=[FailsOnSecondActEntity(name=_ENTITY_NAMES[0])],
          max_steps=5,
          log=log,
      )

    self.assertEqual([entry['thread'] for entry in log], [_ENTITY_NAMES[0]])

  def test_a_run_that_raised_does_not_log_into_the_next_run(self):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=list(_ENTITY_NAMES)
    )
    with self.assertRaisesRegex(RuntimeError, 'model API error'):
      env.run_loop(
          game_masters=[gm],
          entities=[FailsOnSecondActEntity(name=_ENTITY_NAMES[0])],
          max_steps=5,
          log=[],
      )
    log = []

    env.run_loop(
        game_masters=[gm],
        entities=[MockEntity(name=_ENTITY_NAMES[1])],
        max_steps=1,
        log=log,
    )

    self.assertEqual([entry['thread'] for entry in log], [_ENTITY_NAMES[1]])

  def test_a_loop_finishing_after_its_run_raised_does_not_log_into_the_next(
      self,
  ):
    env = asynchronous.Asynchronous(sleep_time=0.0)
    gm = SelectiveGMEntity(
        name='game_master', eligible_names=['failing', 'slow']
    )
    slow_in_act = threading.Event()
    release_slow = threading.Event()
    slow_thread: list[threading.Thread] = []

    class FailingEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        slow_in_act.wait(timeout=5.0)
        raise RuntimeError('model API error')

    class SlowEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        slow_thread.append(threading.current_thread())
        slow_in_act.set()
        release_slow.wait(timeout=5.0)
        return super().act(action_spec)

    class NextRunEntity(MockEntity):

      @override
      def act(
          self,
          action_spec: entity_lib.ActionSpec = entity_lib.DEFAULT_ACTION_SPEC,
      ) -> str:
        # The slow loop of the run that raised finishes its step only now,
        # while this next run is going.
        release_slow.set()
        slow_thread[0].join(timeout=5.0)
        return super().act(action_spec)

    with self.assertRaisesRegex(RuntimeError, 'model API error'):
      env.run_loop(
          game_masters=[gm],
          entities=[FailingEntity('failing'), SlowEntity('slow')],
          max_steps=5,
          log=[],
      )
    gm.set_eligible([_ENTITY_NAMES[0]])
    log = []

    env.run_loop(
        game_masters=[gm],
        entities=[NextRunEntity(name=_ENTITY_NAMES[0])],
        max_steps=1,
        log=log,
    )

    self.assertFalse(slow_thread[0].is_alive())
    self.assertEqual([entry['thread'] for entry in log], [_ENTITY_NAMES[0]])


if __name__ == '__main__':
  absltest.main()
