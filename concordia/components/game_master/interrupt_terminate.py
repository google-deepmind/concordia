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

"""Terminate component for interrupt-driven game master orchestration.

Ends the simulation once the scheduler has processed `max_ticks` ticks.
"""

from concordia.components.game_master import interrupt_scheduling
from concordia.components.game_master import terminate as terminate_components
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component


class InterruptTerminate(
    entity_component.ContextComponent, entity_component.ComponentWithLogging
):
  """Terminates when the entity scheduler reaches its `max_ticks`."""

  def __init__(
      self,
      scheduler_component_key: str = (
          interrupt_scheduling.DEFAULT_SCHEDULER_COMPONENT_KEY
      ),
      pre_act_label: str = terminate_components.DEFAULT_TERMINATE_PRE_ACT_LABEL,
  ):
    super().__init__()
    self._scheduler_key = scheduler_component_key
    self._pre_act_label = pre_act_label

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    if action_spec.output_type != entity_lib.OutputType.TERMINATE:
      return ''
    scheduler = self.get_entity().get_component(
        self._scheduler_key, type_=interrupt_scheduling.EntityScheduler
    )
    if scheduler.should_terminate():
      self._logging_channel({
          'Key': self._pre_act_label,
          'Summary': f'Reached max ticks ({scheduler.get_tick_count()}).',
          'Value': 'Yes',
      })
      return entity_lib.BINARY_OPTIONS['affirmative']
    return entity_lib.BINARY_OPTIONS['negative']

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    pass
