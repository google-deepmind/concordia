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

"""A single human resident for the asynchronous Island engine."""

from collections.abc import Callable, Mapping, Sequence
import copy
import json
import threading
from typing import Any

from concordia.components.agent import concat_act_component
from concordia.components.agent import observation as observation_lib
from concordia.language_model import language_model
from concordia.typing import entity


class Session:
  """Bridges a blocking entity turn and a single player's browser.

  The engine owns the resident thread. HTTP handlers only read a snapshot or
  complete the one outstanding request, never access the simulation itself.
  """

  def __init__(
      self,
      name: str,
      bio: str,
      memories: Sequence[str] = (),
  ):
    self._name = name
    self._bio = bio
    self._memories = list(memories)
    self.refresh_scene: Callable[[], None] | None = None
    self._auto_sim = False
    self._can_delegate = False
    self._sections: dict[str, str] = {}
    self._ticks: dict[int, dict[str, Any]] = {}
    self._condition = threading.Condition()
    self._turn_id = 0
    self._turn: dict[str, Any] | None = None
    self._answer: str | None = None
    self._observations: list[str] = []
    self._location = ''
    self._nearby: list[str] = []
    self._time = ''
    self._closed = False
    self._error = ''

  @property
  def name(self) -> str:
    return self._name

  def observe(self, observation: str) -> None:
    with self._condition:
      self._observations.append(observation)

  def set_scene(
      self, time: str, locations: dict[str, str], tick: int = 0
  ) -> None:
    """Keep only the player's place and the names of others there."""
    with self._condition:
      if self._ticks and tick < max(self._ticks):
        return
      self._time = time
      self._location = locations[self.name]
      self._nearby = sorted(
          name
          for name, place in locations.items()
          if name != self.name and place == self._location and place
      )

      visible = [self.name, *self._nearby]
      self._ticks[tick] = {
          'tick': tick,
          'time': time,
          'agents': {name: [self._location, 'observed', 0] for name in visible},
          'conversations': [],
      }

  def history(self) -> dict[str, Any]:
    """Return only observed locations in the world viewer's tick format."""
    with self._condition:
      ticks = copy.deepcopy(list(self._ticks.values()))
      current = max(self._ticks, default=-1)
      seen = {}
      for tick in ticks:
        for name in tick['agents']:
          seen[name] = {'inventory': {}, 'acquired_tick': {}}
      return {
          'synthetic': False,
          'current_tick': current,
          'max_ticks': current,
          'evidence_ticks': list(self._ticks),
          'agents': seen,
          'ticks': ticks,
      }

  def set_auto_sim(self, enabled: bool) -> None:
    """Release a pending decision to the resident's own agent, or opt back in."""
    with self._condition:
      if self._closed or (enabled and not self._can_delegate):
        raise ValueError('No active AI decision component is available.')
      self._auto_sim = enabled
      self._condition.notify_all()

  def snapshot(self) -> dict[str, Any]:
    """Copy the public view atomically without retaining mutable aliases."""
    with self._condition:
      status = 'waiting' if self._turn else 'running'
      if self._closed:
        status = 'error' if self._error else 'finished'
      return {
          'status': status,
          'error': self._error,
          'player': {
              'name': self.name,
              'bio': self._bio,
              'memories': self._memories.copy(),
          },
          'sections': self._sections.copy(),
          'tick': max(self._ticks, default=-1),
          'auto_sim': self._auto_sim,
          'can_delegate': self._can_delegate,
          'time': self._time,
          'location': self._location,
          'nearby': self._nearby.copy(),
          'observations': self._observations.copy(),
          'turn': self._turn.copy() if self._turn else None,
      }

  def act(
      self,
      action_spec: entity.ActionSpec = entity.DEFAULT_ACTION_SPEC,
      *,
      contexts: Mapping[str, str] | None = None,
      decide: Callable[[], str] | None = None,
  ) -> str:
    """Present the actual resident component inputs for this decision."""
    if self.refresh_scene:
      self.refresh_scene()
    with self._condition:
      self._sections = {
          name: text.strip()
          for name, text in (contexts or {}).items()
          if text.strip()
      }
    if action_spec.tag == 'speech':
      return self.request('dialogue', 'What do you say?', decide)
    prompt = action_spec.call_to_action.replace('{name}', self.name)
    return self.request('action', prompt, decide)

  def request(
      self, kind: str, prompt: str, decide: Callable[[], str] | None = None
  ) -> str:
    """Wait for human input or explicit delegation, never holding a lock during inference."""
    with self._condition:
      if self._closed or self._turn or self._answer is not None:
        raise RuntimeError('Session closed or turn already pending.')
      self._can_delegate = decide is not None
      self._turn_id += 1
      self._turn = dict(turn_id=self._turn_id, kind=kind, prompt=prompt)
      self._condition.wait_for(
          lambda: self._closed or self._auto_sim or self._answer is not None
      )
      self._turn = None
      if self._closed:
        raise RuntimeError('Session closed while waiting for input.')
      if self._answer is not None:
        action, self._answer = self._answer, None
        return action
    if decide is None:
      raise RuntimeError('Auto-Sim requires a configured AI component.')
    action = decide()
    self.observe(f'{self.name} (AI): {action}')
    return action

  def submit(self, turn_id: int, action: str) -> None:
    """Accept a nonempty answer at most once, even across browser tabs."""
    with self._condition:
      if self._auto_sim or not self._turn or turn_id != self._turn_id:
        raise ValueError('This turn is no longer available.')
      if not action.strip() or len(action) > 2000:
        raise ValueError('Expected 1 to 2000 characters.')
      self._answer = action.strip()
      self._observations.append(f'{self.name}: {self._answer}')
      self._turn = None
      self._condition.notify_all()

  def close(self, error: Exception | None = None) -> None:
    """End play and release any pending request, keeping details server-side."""
    with self._condition:
      if error is not None and not self._error:
        self._error = (
            f'Simulation failed ({type(error).__name__}). '
            'See the server terminal for the full error.'
        )
      self._closed = True
      self._turn = None
      self._condition.notify_all()


class PlayerObservation(observation_lib.ObservationToMemory):
  """Mirror the selected resident's observations without altering its memory."""

  def __init__(self, session: Session):
    super().__init__()
    self._session = session

  def pre_observe(self, observation: str) -> str:
    self._session.observe(observation)
    return super().pre_observe(observation)


class PlayerAct(concat_act_component.ConcatActComponent):
  """Use the resident's regular decision component only on explicit opt-in."""

  def __init__(
      self,
      session: Session,
      model: language_model.LanguageModel,
      component_order: Sequence[str],
      *,
      randomize_choices: bool = True,
      prefix_entity_name: bool = True,
  ):
    super().__init__(
        model=model,
        component_order=component_order,
        randomize_choices=randomize_choices,
        prefix_entity_name=prefix_entity_name,
    )
    self._session = session

  def get_action_attempt(
      self, contexts: Mapping[str, str], action_spec: entity.ActionSpec
  ) -> str:
    # Include live replies and human decisions that occurred outside the
    # resident's ordinary observation phase, including closing utterances.
    journal = self._session.snapshot()['observations']
    inputs = dict(contexts)
    if journal:
      inputs['Player journal'] = '\n'.join(journal[-50:])
    # Measurement tasks deliberately contribute no prompt text. Show their
    # real schedule progress and player results only in the browser.
    sections = inputs.copy()
    if 'ExperienceReflection' in contexts:
      reflection = self.get_entity().get_component('ExperienceReflection')
      state = reflection.get_state()
      sections['ExperienceReflection'] = (
          f"Ticks observed: {state['tick_count']}\nScheduled results:\n"
          + json.dumps(state['results'], indent=2, ensure_ascii=False)
      )
    decide = super().get_action_attempt
    return self._session.act(
        action_spec,
        contexts=sections,
        decide=lambda: decide(inputs, action_spec),
    )


def observation_component(
    session: Session | None,
) -> observation_lib.ObservationToMemory:
  """Mirror observations only for the selected resident."""
  if session is not None:
    return PlayerObservation(session)
  return observation_lib.ObservationToMemory()


def acting_component(
    session: Session | None,
    model: language_model.LanguageModel,
    component_order: Sequence[str],
    *,
    randomize_choices: bool = True,
    prefix_entity_name: bool = True,
) -> concat_act_component.ConcatActComponent:
  """Keep each prefab's own context ordering and Auto-Sim behavior."""
  if session is not None:
    return PlayerAct(
        session,
        model,
        component_order,
        randomize_choices=randomize_choices,
        prefix_entity_name=prefix_entity_name,
    )
  return concat_act_component.ConcatActComponent(
      model=model,
      component_order=component_order,
      randomize_choices=randomize_choices,
      prefix_entity_name=prefix_entity_name,
  )
