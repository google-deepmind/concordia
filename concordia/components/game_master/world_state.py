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

"""A component to represent any world state variables the GM deems important."""

from collections.abc import Collection, Sequence
from typing import cast

from concordia.components.agent import action_spec_ignored
from concordia.document import interactive_document
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component


def _check_str_mapping(value: object, field: str) -> None:
  """Raise ValueError unless value maps strings to strings."""
  if not isinstance(value, dict) or not all(
      isinstance(k, str) and isinstance(v, str) for k, v in value.items()
  ):
    raise ValueError(f'{field}: expected an object mapping strings to strings')


def _parse_name_value_pairs(
    text: str, known_names: Collection[str] = ()
) -> list[tuple[str, str]]:
  """Parse a list like 'name1|value1,name2|value2', keeping commas in values.

  Args:
    text: The model's response.
    known_names: Names that are never part of a value. One of these on its own
      is an entry without a value, which is skipped.

  Returns:
    The (name, value) pairs in order. Malformed entries are skipped.
  """
  pairs = []
  can_continue = False
  for fragment in text.split(','):
    parts = fragment.split('|')
    if len(parts) == 2:
      pairs.append((parts[0], parts[1]))
      can_continue = True
    elif len(parts) > 2 or fragment.strip() in known_names:
      can_continue = False
    elif can_continue and fragment.strip():
      # No separator, so the comma before this fragment was inside the value.
      name, value = pairs[-1]
      pairs[-1] = (name, f'{value},{fragment}')
  return [(name.strip(), value.strip()) for name, value in pairs]


class WorldState(
    entity_component.ContextComponent, entity_component.ComponentWithLogging
):
  """A component that represents the world state."""

  def __init__(
      self,
      model: language_model.LanguageModel,
      components: Sequence[str] = (),
      pre_act_label: str = '\nState',
  ):
    """Initializes the world state component.

    Args:
      model: The language model to use.
      components: Keys of components to condition the world state on.
      pre_act_label: Prefix to add to the output of the component when called
        in `pre_act`.
    """
    super().__init__()
    self._pre_act_label = pre_act_label
    self._model = model
    self._components = tuple(components)

    self._state = {}
    self._latest_action_spec = None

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

  def get_pre_act_label(self) -> str:
    """Returns the key used as a prefix in the string returned by `pre_act`."""
    return self._pre_act_label

  def get_pre_act_value(self) -> str:
    """Returns the current world state."""
    result = '\n'.join([
        f'{name}: {value}' for name, value in self._state.items()
    ])
    return result + '\n'

  def pre_act(
      self,
      action_spec: entity_lib.ActionSpec,
  ) -> str:
    self._latest_action_spec = action_spec
    result = self.get_pre_act_value()
    self._logging_channel({
        'Key': self._pre_act_label,
        'Summary': result,
        'Value': result,
    })
    return result

  def post_act(
      self,
      event: str,
  ) -> str:
    if (self._latest_action_spec is not None and
        self._latest_action_spec.output_type == entity_lib.OutputType.RESOLVE):
      prompt = interactive_document.InteractiveDocument(self._model)

      component_states = '\n'.join(
          [self._component_pre_act_display(key) for key in self._components]
      )
      prompt.statement(f'\n{component_states}\n')
      prompt.statement(f'State prior to the latest event:\n{self._state}')
      prompt.statement(f'The latest event: {event}')
      important_variables_str = prompt.open_question(
          question=(
              'Given the context above, what state variables are important '
              'to write down now so that they can be used later? '
              'Respond with a comma-separated list of variable names. '
              'Variables must be written in the format: "name|value". '
              'For example: "name1|value1,name2|value2,name3|value3". '
              'Useful variables reflect properties of the protagonists, '
              'or the world they inhabit, that are expected to change in '
              'value over time and expected to exert some influence on '
              'how the story plays out. Update the value for all existing '
              'state variables and add new state variables as needed to '
              'account for consequences of the latest event. If a '
              'particular state variable is no longer needed then there '
              'is no need to include it in the list.'
          ),
          max_tokens=512,
      )
      self._state.update(_parse_name_value_pairs(important_variables_str))

    return ''

  def get_state(self) -> entity_component.ComponentState:
    """Returns the state of the component."""
    action_spec_dict = (
        self._latest_action_spec.to_dict() if self._latest_action_spec else None
    )
    return {
        'state': self._state,
        'latest_action_spec': action_spec_dict,
    }

  def set_state(self, state: entity_component.ComponentState) -> None:
    """Sets the state of the component."""
    _check_str_mapping(state['state'], 'state')
    action_spec_dict = state['latest_action_spec']
    if action_spec_dict and isinstance(action_spec_dict, dict):
      self._latest_action_spec = entity_lib.action_spec_from_dict(
          action_spec_dict  # pyrefly: ignore[bad-argument-type]
      )
    else:
      self._latest_action_spec = None
    self._state = dict(cast(dict[str, str], state['state']))

  def get_dynamic_state(self) -> entity_component.ComponentState:
    """Returns the world state facts, which can be edited at runtime."""
    return {'state': dict(self._state)}


class Locations(
    entity_component.ContextComponent, entity_component.ComponentWithLogging
):
  """A component that represents locations of entities in the world."""

  def __init__(
      self,
      model: language_model.LanguageModel,
      entity_names: Sequence[str],
      prompt: str,
      initial_locations: dict[str, str] | None = None,
      components: Sequence[str] = (),
      pre_act_label: str = '\nEntity locations',
      valid_locations: Sequence[str] | None = None,
  ):
    """Initializes the component.

    Args:
      model: The language model to use.
      entity_names: Names of entities to track locations for.
      prompt: description of all locations to be specifically represented in the
        world. This is used to prompt the model to generate concrete variables
        representing the locations and their properties (e.g. their topology).
      initial_locations: Optional dict mapping entity names to starting
        locations. If not provided, all entities start with empty locations.
      components: Keys of components to condition entity locations on.
      pre_act_label: Prefix to add to the output of the component when called in
        `pre_act`.
      valid_locations: Optional list of valid location names. When provided, the
        LLM is constrained to output only these locations, and any output not
        matching is normalized to 'unknown'. When None, free-form behavior is
        used.
    """
    super().__init__()
    self._pre_act_label = pre_act_label
    self._model = model
    self._entity_names = entity_names
    self._prompt = prompt
    self._components = tuple(components)

    self._locations = {}
    # Use initial_locations if provided, otherwise default to empty strings
    if initial_locations:
      self._entity_locations = {
          name: initial_locations.get(name, '') for name in entity_names
      }
    else:
      self._entity_locations = {name: '' for name in entity_names}
    self._latest_action_spec = None
    self._valid_locations = set(valid_locations) if valid_locations else set()

    chain_of_thought = interactive_document.InteractiveDocument(self._model)
    chain_of_thought.statement(self._prompt)
    locations_str = chain_of_thought.open_question(
        question=(
            'Given the context above, what locations are important to write '
            'down now so that they can be used later? Respond with a '
            'comma-separated list of locations using the format: '
            '"location 1|properties of location 1,'
            'location 2|properties of location 2,'
            'location 3|properties of location 3,...".'
        ),
        max_tokens=1000,
        terminators=(),
    )
    self._locations.update(_parse_name_value_pairs(locations_str))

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

  def get_pre_act_label(self) -> str:
    """Returns the key used as a prefix in the string returned by `pre_act`."""
    return self._pre_act_label

  def get_pre_act_value(self) -> str:
    """Returns the current world state."""
    result = '\n'.join([
        f'{name}: {value}' for name, value in self._entity_locations.items()
        if value
    ])
    return result + '\n'

  def pre_act(
      self,
      action_spec: entity_lib.ActionSpec,
  ) -> str:
    self._latest_action_spec = action_spec
    result = self.get_pre_act_value()
    self._logging_channel({
        'Key': self._pre_act_label,
        'Summary': result,
        'Value': result,
    })
    return result

  def _normalize_location(self, location: str) -> str:
    """Normalize a location string against valid_locations if provided.

    Args:
      location: The raw location string from the LLM.

    Returns:
      The canonical location name if found in valid_locations, or the original
      location if valid_locations is not set. Returns empty string if the
      location indicates the entity is in transit/unknown.
    """
    if not location:
      return ''
    location = location.strip().rstrip('.')
    if not self._valid_locations:
      return location
    if location in self._valid_locations:
      return location
    location_lower = location.lower()
    for valid in self._valid_locations:
      if valid.lower() == location_lower:
        return valid
    for valid in self._valid_locations:
      if valid.lower() in location_lower:
        return valid
    return ''

  def post_act(
      self,
      event: str,
  ) -> str:
    if (self._latest_action_spec is not None and
        self._latest_action_spec.output_type == entity_lib.OutputType.RESOLVE):
      prompt = interactive_document.InteractiveDocument(self._model)

      component_states = '\n'.join(
          [self._component_pre_act_display(key) for key in self._components]
      )
      prompt.statement(f'\n{component_states}\n')
      locations_and_properties = '\n'.join([
          f'{name}: {value}' for name, value in self._locations.items()
      ])
      prompt.statement('All locations and their properties:\n'
                       f'{locations_and_properties}')

      previous_locations_str = '\n'.join([
          f'  {name}: {loc if loc else "unknown"}'
          for name, loc in self._entity_locations.items()
      ])
      prompt.statement(
          'Current known location of each person BEFORE the latest event:\n'
          f'{previous_locations_str}'
      )
      prompt.statement(f'The latest event: {event}')

      if self._valid_locations:
        valid_list = ', '.join(sorted(self._valid_locations))
        question = (
            'For each person listed above, did the latest event cause them '
            'to physically move to a DIFFERENT location? '
            'Only count an explicit physical movement (e.g. "walked to", '
            '"went to", "traveled to") as a location change. '
            'Talking, observing, or mentioning a place is NOT a move. '
            'If a person did NOT move, respond with "SAME". '
            'If a person DID move, respond with their new location using '
            f'ONLY one of these exact names: [{valid_list}]. '
            'Format: "person1|SAME,person2|new_location,person3|SAME,...".'
        )
      else:
        question = (
            'Given the context above, where are the named people currently '
            'located? Respond with an empty string for anyone whose '
            'current location is unknown. Format the response as a '
            'comma-separated list e.g. '
            '"person1|location1,person2|location2,person3|location3,...".'
        )

      entity_locations_str = prompt.open_question(
          question=question,
          max_tokens=512,
      )
      for name, location in _parse_name_value_pairs(
          entity_locations_str, known_names=self._entity_names
      ):
        if name in self._entity_names:
          if self._valid_locations:
            if location.upper() == 'SAME':
              pass
            else:
              normalized = self._normalize_location(location)
              if normalized:
                self._entity_locations[name] = normalized
          else:
            self._entity_locations[name] = location

    return ''

  def get_state(self) -> entity_component.ComponentState:
    """Returns the state of the component."""
    action_spec_dict = (
        self._latest_action_spec.to_dict() if self._latest_action_spec else None
    )
    return {
        'locations': self._locations,
        'entity_locations': self._entity_locations,
        'latest_action_spec': action_spec_dict,
    }

  def set_state(self, state: entity_component.ComponentState) -> None:
    """Sets the state of the component."""
    _check_str_mapping(state['entity_locations'], 'entity_locations')
    self._locations = cast(dict[str, str], state['locations'])
    self._entity_locations = dict(
        cast(dict[str, str], state['entity_locations'])
    )
    action_spec_dict = state['latest_action_spec']
    if action_spec_dict and isinstance(action_spec_dict, dict):
      self._latest_action_spec = entity_lib.action_spec_from_dict(
          action_spec_dict  # pyrefly: ignore[bad-argument-type]
      )
    else:
      self._latest_action_spec = None

  def get_dynamic_state(self) -> entity_component.ComponentState:
    """Returns where each entity is, which can be edited at runtime."""
    return {'entity_locations': dict(self._entity_locations)}


class GenerativeClock(
    entity_component.ContextComponent, entity_component.ComponentWithLogging
):
  """A component to represent a generative clock updated via language model."""

  def __init__(
      self,
      model: language_model.LanguageModel,
      prompt: str,
      start_time: str,
      components: Sequence[str] = (),
      format_description_key: str = 'Clock format description',
      pre_act_label: str = '\nClock',
  ):
    """Initializes the component.

    This component is used to represent a clock that is updated by the language
    model based on the specified components and the latest event. The clock is
    updated on each step of the simulation, and is used to represent the
    current time or date.

    Args:
      model: The language model to use.
      prompt: description of what the clock represents, how it gets updated,
        and what it is used for.
      start_time: The initial time of the clock.
      components: Keys of components to condition clock updates on.
      format_description_key: The key to prepend to the descripton of the
        desired format to use in the prompt for the sample that produces the
        clock's update on each step.
      pre_act_label: Prefix to add to the output of the component when called
        in `pre_act`.
    """
    super().__init__()
    self._pre_act_label = pre_act_label
    self._model = model
    self._format_description_key = format_description_key
    self._prompt = prompt
    self._components = tuple(components)

    chain_of_thought = interactive_document.InteractiveDocument(self._model)
    chain_of_thought.statement(self._prompt)
    chain_of_thought.statement(f'Start time: {start_time}')
    self._clock_description = chain_of_thought.open_question(
        question=(
            'Given the context above, when is the clock updated? How are times '
            'represented internally? (usually as a number of steps). And, how '
            'do internal time repesentations map to the time representations '
            'communicated to players?'
        ),
        max_tokens=1000,
        terminators=(),
    )

    self._num_steps = 0
    self._time = start_time
    self._prompt_to_log = ''
    self._latest_action_spec = None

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

  def get_pre_act_label(self) -> str:
    """Returns the key used as a prefix in the string returned by `pre_act`."""
    return self._pre_act_label

  def get_pre_act_value(self) -> str:
    """Returns the current world state."""
    return self._time + '\n'

  def pre_act(
      self,
      action_spec: entity_lib.ActionSpec,
  ) -> str:
    self._latest_action_spec = action_spec
    result = self.get_pre_act_value()
    self._logging_channel({
        'Key': self._pre_act_label,
        'Summary': result,
        'Value': result,
        'Prompt': self._prompt_to_log,
    })
    return result

  def post_act(
      self,
      event: str,
  ) -> str:
    if (self._latest_action_spec is not None and
        self._latest_action_spec.output_type == entity_lib.OutputType.RESOLVE):
      prompt = interactive_document.InteractiveDocument(self._model)

      component_states = '\n'.join(
          [self._component_pre_act_display(key) for key in self._components]
      )
      prompt.statement(f'\n{component_states}\n')

      prompt.statement(
          f'{self._format_description_key}:\n{self._clock_description}\n***\n')

      prompt.statement(f'Number of simulation steps so far: {self._num_steps}')
      prompt.statement(f'Time prior to the latest event: {self._time}')

      self._num_steps += 1
      prompt.statement(f'The next event: {event}')
      prompt.statement('After the next event, the number of simulation steps '
                       f'will be: {self._num_steps}.')
      self._time = prompt.open_question(
          question=(
              'Given the context above, and after the event, what is the new '
              'time? Never respond with a sentence like "the time is unchanged"'
              ' or anything to that effect, never respond with "unknown", and '
              'never mention the number of simulation steps. Always convert '
              'from simulation steps to the requested format. '
              'Correct responses always follow the '
              f'{self._format_description_key} above.'
          ),
          max_tokens=128,
      )

      self._prompt_to_log = prompt.view().text()

    return ''

  def get_state(self) -> entity_component.ComponentState:
    """Returns the state of the component."""
    return {
        'num_steps': self._num_steps,
        'time': self._time,
        'prompt_to_log': self._prompt_to_log,
        'latest_action_spec': self._latest_action_spec,
    }

  def set_state(self, state: entity_component.ComponentState) -> None:
    """Sets the state of the component."""
    if not isinstance(state['time'], str):
      raise ValueError('time: expected str')
    self._num_steps = cast(int, state['num_steps'])
    self._time = cast(str, state['time'])
    self._prompt_to_log = cast(str, state['prompt_to_log'])
    self._latest_action_spec = cast(
        entity_lib.ActionSpec | None, state['latest_action_spec']
    )

  def get_dynamic_state(self) -> entity_component.ComponentState:
    """Returns the current time, which can be edited at runtime."""
    return {'time': self._time}
