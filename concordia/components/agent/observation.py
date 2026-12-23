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

"""A simple component to receive observations."""


from concordia.components.agent import action_spec_ignored
from concordia.components.agent import memory as memory_component
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component

DEFAULT_OBSERVATION_COMPONENT_KEY = '__observation__'
DEFAULT_OBSERVATION_PRE_ACT_LABEL = (
    'Observations (ordered from oldest to latest)')

OBSERVATION_TAG = '[observation]'


class ObservationToMemory(action_spec_ignored.ActionSpecIgnored):
  """A component that adds observations to the memory."""

  def __init__(
      self,
      memory_component_key: str = (
          memory_component.DEFAULT_MEMORY_COMPONENT_KEY
      ),
  ):
    """Initializes the observation component.

    Args:
      memory_component_key: Name of the memory component to add observations to
        in `pre_observe` and to retrieve observations from in `pre_act`.
    """
    super().__init__('')
    self._memory_component_key = memory_component_key

  def pre_observe(
      self,
      observation: str,
  ) -> str:
    memory = self.get_entity().get_component(
        self._memory_component_key, type_=memory_component.Memory
    )
    observations = observation.split('\n\n\n')
    for observation in observations:
      if observation:
        memory.add(f'{OBSERVATION_TAG} {observation}')
    return ''

  def _make_pre_act_value(self) -> str:
    return ''

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    """Returns nothing: this component only adds observations to memory."""
    del action_spec
    return ''

  def get_state(self) -> entity_component.ComponentState:
    """Returns the state of the component."""
    return {
        'memory_component_key': self._memory_component_key,
    }

  def set_state(self, state: entity_component.ComponentState) -> None:
    """Sets the state of the component."""
    if 'memory_component_key' in state:
      self._memory_component_key = state['memory_component_key']  # pyrefly: ignore[bad-assignment]


class LastNObservations(
    action_spec_ignored.ActionSpecIgnored, entity_component.ComponentWithLogging
):
  """A simple component to receive observations."""

  def __init__(
      self,
      history_length: int,
      memory_component_key: str = (
          memory_component.DEFAULT_MEMORY_COMPONENT_KEY
      ),
      pre_act_label: str = DEFAULT_OBSERVATION_PRE_ACT_LABEL,
  ):
    """Initializes the observation component.

    Args:
      history_length: The maximum number of observations to retrieve in
        `pre_act`.
      memory_component_key: Name of the memory component to add observations to
        in `pre_observe` and to retrieve observations from in `pre_act`.
      pre_act_label: Prefix to add to the output of the component when called in
        `pre_act`.
    """
    super().__init__(pre_act_label)
    self._memory_component_key = memory_component_key
    if not isinstance(history_length, int):
      raise TypeError(
          f'history_length must be an int, got {type(history_length).__name__}'
          f' ({history_length}). Use e.g. 1_000_000 instead of 1e6.'
      )
    self._history_length = history_length

  def _make_pre_act_value(self) -> str:
    """Returns the latest observations to preact."""
    if self._history_length <= 0:
      # A non-positive history length disables observations: return an empty
      # string so nothing is added to the prompt. We also skip the memory
      # lookup, since retrieve_recent rejects a limit <= 0.
      self._logging_channel({'Key': self.get_pre_act_label(), 'Value': []})
      return ''

    memory = self.get_entity().get_component(
        self._memory_component_key, type_=memory_component.Memory
    )

    mems = memory.retrieve_recent(limit=self._history_length)
    # Remove memories that are not observations.
    mems = [mem for mem in mems if OBSERVATION_TAG in mem]
    result = '\n'.join(mems) + '\n'
    self._logging_channel(
        {'Key': self.get_pre_act_label(), 'Value': result.splitlines()}
    )

    return result

  def pre_act(
      self,
      action_spec: entity_lib.ActionSpec,
  ) -> str:
    """Adds nothing to the prompt when the history length is non-positive."""
    if self._history_length <= 0:
      return ''
    return super().pre_act(action_spec)

  def get_state(self) -> entity_component.ComponentState:
    """Converts the component to JSON data."""
    return {
        'memory_component_key': self._memory_component_key,
        'history_length': self._history_length,
        'pre_act_label': self.get_pre_act_label(),
    }

  def set_state(self, state: entity_component.ComponentState) -> None:
    """Sets the component state from JSON data."""
    if 'memory_component_key' in state:
      self._memory_component_key = state['memory_component_key']  # pyrefly: ignore[bad-assignment]
    if 'history_length' in state:
      self._history_length = state['history_length']  # pyrefly: ignore[bad-assignment]


class ObservationsSinceLastPreAct(
    action_spec_ignored.ActionSpecIgnored, entity_component.ComponentWithLogging
):
  """A component to retrieve observations added since the last ``pre_act``.

  Relies on the assumption that ``memory.retrieve_recent()`` returns
  memories in chronological (append) order and that memories are never
  deleted, so ``len(all_recent)`` is a monotonically increasing watermark.
  """

  def __init__(
      self,
      memory_component_key: str = (
          memory_component.DEFAULT_MEMORY_COMPONENT_KEY
      ),
      pre_act_label: str = DEFAULT_OBSERVATION_PRE_ACT_LABEL,
  ):
    """Initializes the observation component.

    Args:
      memory_component_key: Name of the memory component to add observations to
        in `pre_observe` and to retrieve observations from in `pre_act`.
      pre_act_label: Prefix to add to the output of the component when called in
        `pre_act`.
    """
    super().__init__(pre_act_label)
    self._memory_component_key = memory_component_key

    # Watermark: total number of memories seen at end of last pre_act.
    self._last_seen_index = 0

  def _make_pre_act_value(self) -> str:
    """Returns all [observation]-tagged memories added since last pre_act."""
    memory = self.get_entity().get_component(
        self._memory_component_key, type_=memory_component.Memory
    )

    # Retrieve all memories to determine current bank size.
    # retrieve_recent returns memories in chronological (append) order;
    all_recent = memory.retrieve_recent(limit=1_000_000)
    new_count = len(all_recent) - self._last_seen_index

    result = ''
    if new_count > 0:
      new_mems = all_recent[-new_count:]
      # Filter to observations only.
      obs_mems = [m for m in new_mems if OBSERVATION_TAG in m]
      if obs_mems:
        result = '\n'.join(obs_mems) + '\n'

    self._last_seen_index = len(all_recent)

    self._logging_channel(
        {'Key': self.get_pre_act_label(), 'Value': result.splitlines()}
    )

    return result

  def get_state(self) -> entity_component.ComponentState:
    """Converts the component to JSON data."""
    with self._lock:
      return {'last_seen_index': self._last_seen_index}

  def set_state(self, state: entity_component.ComponentState) -> None:
    """Sets the component state from JSON data."""
    with self._lock:
      # Support loading from both old and new state formats.
      if 'last_seen_index' in state:
        self._last_seen_index = state['last_seen_index']  # pyrefly: ignore[bad-assignment]
      elif 'num_since_last_pre_act' in state:
        # Legacy format — can't reconstruct exact index, so start fresh.
        self._last_seen_index = 0
