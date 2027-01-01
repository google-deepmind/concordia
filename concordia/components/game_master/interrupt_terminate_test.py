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

"""Tests for InterruptTerminate."""

import datetime
from unittest import mock

from absl.testing import absltest
from concordia.components.game_master import interrupt_scheduling
from concordia.components.game_master import interrupt_terminate
from concordia.components.game_master import interrupt_time_model
from concordia.typing import entity as entity_lib

_TERMINATE = entity_lib.ActionSpec(
    call_to_action='',
    output_type=entity_lib.OutputType.TERMINATE,
    options=tuple(entity_lib.BINARY_OPTIONS.values()),
)


def _make(max_ticks):
  scheduler = interrupt_scheduling.EntityScheduler(
      player_names=['Alice'],
      time_model=interrupt_time_model.DatetimeTimeModel(
          datetime.datetime(2026, 1, 1, 9, 0)
      ),
      max_ticks=max_ticks,
  )
  component = interrupt_terminate.InterruptTerminate()
  entity = mock.MagicMock()
  entity.get_component.return_value = scheduler
  component.set_entity(entity)
  return scheduler, component


class InterruptTerminateTest(absltest.TestCase):

  def test_terminates_once_max_ticks_is_reached(self):
    scheduler, component = _make(max_ticks=2)
    self.assertEqual(component.pre_act(_TERMINATE), 'No')
    scheduler.increment_tick()
    self.assertEqual(component.pre_act(_TERMINATE), 'No')
    scheduler.increment_tick()
    self.assertEqual(component.pre_act(_TERMINATE), 'Yes')

  def test_never_terminates_without_max_ticks(self):
    scheduler, component = _make(max_ticks=None)
    for _ in range(10):
      scheduler.increment_tick()
    self.assertEqual(component.pre_act(_TERMINATE), 'No')

  def test_other_output_types_are_empty(self):
    _, component = _make(max_ticks=0)
    self.assertEqual(
        component.pre_act(
            entity_lib.ActionSpec(
                call_to_action='', output_type=entity_lib.OutputType.RESOLVE
            )
        ),
        '',
    )


if __name__ == '__main__':
  absltest.main()
