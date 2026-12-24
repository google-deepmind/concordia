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

"""Component that helps a game master decide whose turn is next."""

from collections.abc import Sequence
import copy
import re
import threading
from typing import Any

from concordia.components.agent import action_spec_ignored
from concordia.document import interactive_document
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component

DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY = '__make_observation__'
DEFAULT_MAKE_OBSERVATION_PRE_ACT_LABEL = '\nPrompt'
DEFAULT_CALL_TO_MAKE_OBSERVATION = (
    'What is the current situation faced by {name}? What do they now observe?'
    ' Only include information of which they are aware.'
)

GET_ACTIVE_ENTITY_QUERY = (
    'Who is being asked about? Respond using only their name and no other '
    'words. Use their full name if known.'
)


def name_from_call_to_action(template: str, call_to_action: str) -> str | None:
  """Returns the name that `template.format(name=...)` put in `call_to_action`.

  The template may mention `{name}` more than once.

  Args:
    template: A call to action template with at least one `{name}`.
    call_to_action: The formatted call to action.

  Returns:
    The name, or None if `call_to_action` doesn't match `template`.
  """
  parts = template.split('{name}')
  if len(parts) < 2:
    return None
  pattern = (
      re.escape(parts[0])
      + '(?P<name>.*)'
      + '(?P=name)'.join(re.escape(part) for part in parts[1:])
  )
  match = re.fullmatch(pattern, call_to_action, flags=re.DOTALL)
  return match.group('name') if match else None


class ObservationQueue:
  """A shared queue for observations that can be used across multiple GMs.

  This allows observations queued in one GM to be delivered by another GM,
  preventing observation loss during GM transitions.
  """

  def __init__(self):
    self._queue = {}
    self._lock = threading.Lock()

  def add(self, entity_name: str, event: str, player_names: Sequence[str]):
    """Adds an event to the queue for the given entity."""
    with self._lock:
      if entity_name.lower().strip() == 'all':
        for player in player_names:
          if player not in self._queue:
            self._queue[player] = []
          self._queue[player].append(event)
      else:
        if entity_name not in self._queue:
          self._queue[entity_name] = []
        self._queue[entity_name].append(event)

  def get_and_clear(self, entity_name: str) -> list[str]:
    """Gets and clears the queue for the given entity."""
    with self._lock:
      if entity_name in self._queue and self._queue[entity_name]:
        events = self._queue[entity_name]
        self._queue[entity_name] = []
        return events
      return []

  def get_all(self) -> dict[str, list[str]]:
    """Returns a deep copy of the entire queue state."""
    with self._lock:
      return copy.deepcopy(self._queue)

  def set_all(self, queue_state: Any):
    """Sets the entire queue state from a deep copy."""
    with self._lock:
      self._queue = copy.deepcopy(queue_state)


class MakeObservation(entity_component.ContextComponent,
                      entity_component.ComponentWithLogging):
  """A component that generates observations to send to players."""

  def __init__(
      self,
      model: language_model.LanguageModel,
      player_names: Sequence[str],
      components: Sequence[str] = (),
      call_to_make_observation: str = DEFAULT_CALL_TO_MAKE_OBSERVATION,
      reformat_observations_in_specified_style: str = '',
      pre_act_label: str = DEFAULT_MAKE_OBSERVATION_PRE_ACT_LABEL,
      external_queue: ObservationQueue | None = None,
      allow_llm_fallback: bool = True,
  ):
    """Initializes the component.

    Args:
      model: The language model to use for the component.
      player_names: Names of players.
      components: Keys of components to condition the observation on.
      call_to_make_observation: The call to action to make the observation.
        Needed to extract the name of the active entity.
      reformat_observations_in_specified_style: If non-empty, the component will
        ask the model to reformat the observation to fit the style specified in
        this string. By default, the component does not reformat the
        observation. When turned on, a reasonable starting style to try in the
        case that you have information from a time component that you want to
        include in the observation is: "The format to use when describing the
        current situation to a player is: "//date or time//situation
        description"."
      pre_act_label: Prefix to add to the output of the component when called in
        `pre_act`.
      external_queue: Optional shared ObservationQueue. If provided, this
        component will use the external queue instead of creating its own. This
        allows observations to persist across GM transitions.
      allow_llm_fallback: If True, when the queue is empty, the LLM will be used
        to generate an observation. If False, an empty observation will be
        returned when the queue is empty. Defaults to True.

    Raises:
      ValueError: If the component order is not None and contains duplicate
        components.
    """
    super().__init__()
    self._model = model
    self._player_names = player_names
    self._components = tuple(components)
    self._reformat_observations_in_specified_style = (
        reformat_observations_in_specified_style
    )
    self._call_to_make_observation = call_to_make_observation
    self._pre_act_label = pre_act_label
    self._allow_llm_fallback = allow_llm_fallback

    # Use external queue if provided, otherwise create one internally
    self._queue = external_queue if external_queue else ObservationQueue()

  def get_named_component_pre_act_value(self, component_name: str) -> str:
    """Returns the pre-act value of a named component of the parent entity."""
    return (
        self.get_entity().get_component(
            component_name, type_=action_spec_ignored.ActionSpecIgnored
        ).get_pre_act_value()
    )

  def get_component_pre_act_label(self, component_name: str) -> str:
    """Returns the pre-act label of a named component of the parent entity."""
    return (
        self.get_entity().get_component(
            component_name, type_=action_spec_ignored.ActionSpecIgnored
        ).get_pre_act_label()
    )

  def _component_pre_act_display(self, key: str) -> str:
    """Returns the pre-act label and value of a named component."""
    return (
        f'{self.get_component_pre_act_label(key)}:\n'
        f'{self.get_named_component_pre_act_value(key)}')

  def _get_active_entity_name_from_call_to_action(
      self, call_to_action: str
  ) -> str:
    """Returns the name of the active entity."""
    name = name_from_call_to_action(
        self._call_to_make_observation, call_to_action
    )
    if name is None:
      raise ValueError(
          f'Call to action {call_to_action} does not match'
          f' {self._call_to_make_observation}. Check that'
          ' call_to_make_observation is set correctly.'
      )
    return name

  def pre_act(
      self,
      action_spec: entity_lib.ActionSpec,
  ) -> str:
    result = ''
    prompt_to_log = ''
    log_entry = {}
    if action_spec.output_type == entity_lib.OutputType.MAKE_OBSERVATION:
      prompt = interactive_document.InteractiveDocument(self._model)
      component_states = '\n'.join(
          [self._component_pre_act_display(key) for key in self._components]
      )
      prompt.statement(f'{component_states}\n')
      prompt.statement(
          f'Working out the answer to: "{action_spec.call_to_action}"'
      )

      active_entity_name = self._get_active_entity_name_from_call_to_action(
          action_spec.call_to_action
      )

      log_entry['Active Entity'] = active_entity_name

      events = self._queue.get_and_clear(active_entity_name)
      log_entry['queue'] = self._queue.get_all()
      if events:
        log_entry['queue_active_entity'] = events
        result = '\n\n\n'.join(events) + '\n\n\n'
      elif self._allow_llm_fallback:
        result = prompt.open_question(
            question=(
                f'What does {active_entity_name} observe now? Never '
                'repeat information that was already provided to '
                f'{active_entity_name} unless absolutely necessary. Keep '
                'the story moving forward.'
            ),
            max_tokens=1200,
            terminators=(),
        )
      else:
        result = ''

      if self._reformat_observations_in_specified_style:
        prompt.statement(
            'Required observation format: '
            f'{self._reformat_observations_in_specified_style}'
        )
        result_without_newlines = result.replace('\n', '').strip()
        correct_format = prompt.yes_no_question(
            question=(
                f'Draft: {active_entity_name} will observe:'
                f' "{result_without_newlines}"\nIs the draft formatted'
                ' correctly in the specified format?'
            )
        )
        if not correct_format:
          result = prompt.open_question(
              question=(
                  f'Reformat {active_entity_name}\'s draft observation '
                  'to fit the required format.'
              ),
              max_tokens=1200,
              terminators=(),
          )

      prompt_to_log = prompt.view().text()

    log_entry['Key'] = self._pre_act_label
    log_entry['Summary'] = result
    log_entry['Value'] = result
    log_entry['Prompt'] = prompt_to_log
    self._logging_channel(log_entry)
    return result

  def get_player_names(self) -> Sequence[str]:
    """Returns the names of the players that observations are made for."""
    return self._player_names

  def add_to_queue(self, entity_name: str, event: str):
    """Adds an event to the queue of events to observe."""
    self._queue.add(entity_name, event, self._player_names)

  def get_state(self) -> entity_component.ComponentState:
    """Returns the state of the component."""
    return {'queue': self._queue.get_all()}

  def set_state(self, state: entity_component.ComponentState) -> None:
    """Sets the state of the component."""
    self._queue.set_all(state['queue'])
