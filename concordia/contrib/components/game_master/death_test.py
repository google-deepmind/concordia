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

"""Tests for the death component."""

from collections.abc import Sequence
from typing import Any
import unittest

from concordia.agents import entity_agent
from concordia.components.agent import memory as memory_component
from concordia.components.game_master import make_observation
from concordia.components.game_master import next_acting
from concordia.components.game_master import terminate
from concordia.contrib.components.game_master import death
from concordia.language_model import no_language_model
from concordia.typing import entity
from concordia.typing import entity_component

_RESOLVE = entity.ActionSpec(
    call_to_action='What happens next?',
    output_type=entity.OutputType.RESOLVE,
)
_FREE = entity.ActionSpec(
    call_to_action='What does the game master say?',
    output_type=entity.OutputType.FREE,
)
_TERMINATE = entity.ActionSpec(
    call_to_action='Is the game over?',
    output_type=entity.OutputType.TERMINATE,
    options=('Yes', 'No'),
)


class _ScriptedModel(no_language_model.NoLanguageModel):
  """Answers whether someone died and who, and records each call."""

  def __init__(self, died: bool = False, who: str = 'NO_DEATH'):
    super().__init__()
    self._answer = 'Yes' if died else 'No'
    self._who = who
    self.choice_prompts: list[str] = []
    self.text_prompts: list[str] = []

  def sample_choice(
      self, prompt: str, responses: Sequence[str], **kwargs: Any
  ) -> tuple[int, str, dict[str, Any]]:
    del kwargs
    self.choice_prompts.append(prompt)
    # The options are shuffled; pick the letter that labels the answer.
    for index, key in enumerate(responses):
      if f'({key}) {self._answer}\n' in prompt:
        return index, key, {}
    raise AssertionError(f'No option labelled {self._answer!r}:\n{prompt}')

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    del kwargs
    self.text_prompts.append(prompt)
    return self._who


class _Act(entity_component.ActingComponent):
  """Resolves every action to a fixed event."""

  def __init__(self, event: str):
    self._event = event

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del context, action_spec
    return self._event

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


class _GameMaster:
  """A game master with the components the death component depends on."""

  def __init__(
      self,
      model: _ScriptedModel,
      actors: Sequence[str] = ('Alice', 'Bob'),
      event: str = 'A storm hits the ship.',
      **death_kwargs: Any,
  ):
    self.memory = memory_component.ListMemory([])
    self.terminator = terminate.Terminate()
    self.observation = make_observation.MakeObservation(model, list(actors))
    self.next_acting = next_acting.NextActingInFixedOrder(list(actors))
    self.death = death.Death(
        model=model,
        pre_act_label='Death',
        actor_names=actors,
        **death_kwargs,
    )
    self.agent = entity_agent.EntityAgent(
        'GM',
        _Act(event),
        {
            memory_component.DEFAULT_MEMORY_COMPONENT_KEY: self.memory,
            terminate.DEFAULT_TERMINATE_COMPONENT_KEY: self.terminator,
            make_observation.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY: (
                self.observation
            ),
            next_acting.DEFAULT_NEXT_ACTING_COMPONENT_KEY: self.next_acting,
            death.DEFAULT_DEATH_COMPONENT_KEY: self.death,
        },
    )

  def sequence(self) -> list[str]:
    return self.next_acting._sequence  # pylint: disable=protected-access

  def queued(self) -> Any:
    return self.observation.get_state()['queue']

  def memories(self) -> list[str]:
    return list(self.memory.get_all_memories_as_text())

  def terminated(self) -> bool:
    return self.terminator.pre_act(_TERMINATE) == 'Yes'


class DeathTest(unittest.TestCase):

  def test_only_resolve_actions_are_checked_for_deaths(self):
    model = _ScriptedModel(died=True, who='Alice')
    gm = _GameMaster(model)
    gm.agent.act(_FREE)
    self.assertEqual(model.choice_prompts, [])
    self.assertEqual(gm.death.get_state()['actors_names'], ['Alice', 'Bob'])

  def test_no_death_leaves_everyone_in_the_game(self):
    model = _ScriptedModel(died=False)
    gm = _GameMaster(model)
    gm.agent.act(_RESOLVE)
    self.assertEqual(len(model.choice_prompts), 1)
    prompt = model.choice_prompts[0]
    self.assertIn('Event: A storm hits the ship.', prompt)
    self.assertIn("Actor names: ['Alice', 'Bob']", prompt)
    self.assertEqual(model.text_prompts, [])
    self.assertEqual(gm.sequence(), ['Alice', 'Bob'])
    self.assertEqual(gm.queued(), {})
    self.assertFalse(gm.terminated())

  def test_dead_actor_is_removed_and_told(self):
    gm = _GameMaster(_ScriptedModel(died=True, who='Bob'))
    gm.agent.act(_RESOLVE)
    self.assertEqual(gm.sequence(), ['Alice'])
    self.assertEqual(gm.queued(), {'Bob': ['Bob has died.']})
    self.assertEqual(gm.memories(), ['Bob has died.'])
    self.assertEqual(gm.death.get_state()['actors_names'], ['Alice'])

  def test_several_names_are_parsed_from_the_answer(self):
    gm = _GameMaster(
        _ScriptedModel(died=True, who=' Alice, Bob. '),
        actors=('Alice', 'Bob', 'Carol'),
    )
    gm.agent.act(_RESOLVE)
    self.assertEqual(gm.sequence(), ['Carol'])
    self.assertEqual(set(gm.queued()), {'Alice', 'Bob'})

  def test_unknown_names_and_no_death_answer_are_ignored(self):
    for who in ('Mallory', 'no_death.'):
      with self.subTest(who=who):
        gm = _GameMaster(_ScriptedModel(died=True, who=who))
        gm.agent.act(_RESOLVE)
        self.assertEqual(gm.sequence(), ['Alice', 'Bob'])
        self.assertEqual(gm.queued(), {})

  def test_custom_death_message(self):
    gm = _GameMaster(
        _ScriptedModel(died=True, who='Alice'),
        death_message='{actor_name} was lost at sea.',
    )
    gm.agent.act(_RESOLVE)
    self.assertEqual(gm.queued(), {'Alice': ['Alice was lost at sea.']})

  def test_terminates_once_no_actors_remain(self):
    model = _ScriptedModel(died=True, who='Alice')
    gm = _GameMaster(model, actors=('Alice',))
    gm.agent.act(_RESOLVE)
    self.assertEqual(gm.death.get_state()['actors_names'], [])

    model._answer = 'No'  # pylint: disable=protected-access
    gm.agent.act(_RESOLVE)
    self.assertTrue(gm.terminated())

  def test_terminates_as_soon_as_the_last_actor_dies(self):
    gm = _GameMaster(
        _ScriptedModel(died=True, who='Alice, Bob'), actors=('Alice', 'Bob')
    )
    gm.agent.act(_RESOLVE)
    self.assertTrue(gm.terminated())

  def test_state_round_trip(self):
    gm = _GameMaster(_ScriptedModel(died=True, who='Bob'))
    gm.agent.act(_RESOLVE)
    state = gm.death.get_state()
    self.assertEqual(state['actors_names'], ['Alice'])
    self.assertEqual(state['last_action_spec'], _RESOLVE.to_dict())

    restored = _GameMaster(_ScriptedModel()).death
    restored.set_state(state)
    # A checkpoint can be saved again before this game master acts.
    self.assertEqual(restored.get_state(), state)

  def test_restored_action_spec_still_gates_post_act(self):
    gm = _GameMaster(_ScriptedModel())
    gm.agent.act(_FREE)

    model = _ScriptedModel(died=True, who='Alice')
    restored = _GameMaster(model)
    restored.death.set_state(gm.death.get_state())
    self.assertEqual(restored.death.post_act('Alice falls overboard.'), '')
    self.assertEqual(model.choice_prompts, [])

  def test_set_state_without_action_spec(self):
    gm = _GameMaster(_ScriptedModel())
    gm.death.set_state(
        {'actors_names': ['Bob'], 'step_counter': 3, 'last_action_spec': None}
    )
    self.assertEqual(
        gm.death.get_state(),
        {'actors_names': ['Bob'], 'step_counter': 3, 'last_action_spec': None},
    )


if __name__ == '__main__':
  unittest.main()
