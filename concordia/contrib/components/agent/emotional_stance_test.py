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

"""Tests for the emotional stance component."""

from collections.abc import Mapping, Sequence
import re
from typing import Any
import unittest

from concordia.agents import entity_agent
from concordia.components.agent import constant
from concordia.components.agent import observation
from concordia.contrib.components.agent import emotional_stance
from concordia.language_model import no_language_model
from concordia.typing import entity
from concordia.typing import entity_component

_EMOTIONS = ['Joy', 'Anger', 'Fear', 'Calm']
_LABEL = "Alice's Emotional Stance: The emotion driving Alice's next action is"


class _ScriptedModel(no_language_model.NoLanguageModel):
  """Picks a given emotion and returns fixed text for the open question."""

  def __init__(self, emotion: str, text: str = 'Alice saw Bob take her seat.'):
    super().__init__()
    self._emotion = emotion
    self._text = text
    self.choice_prompts: list[str] = []
    self.text_prompts: list[str] = []

  def sample_choice(
      self, prompt: str, responses: Sequence[str], **kwargs: Any
  ) -> tuple[int, str, Mapping[str, Any]]:
    del kwargs
    self.choice_prompts.append(prompt)
    # Choices are shuffled, so find the letter shown for the wanted emotion.
    letter = re.findall(rf'\(([a-z])\) {self._emotion}\n', prompt)[-1]
    return responses.index(letter), letter, {}

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    del kwargs
    self.text_prompts.append(prompt)
    return self._text


class _Act(entity_component.ActingComponent):
  """Returns the stance component's context as the action."""

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del action_spec
    return context['stance']

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


def _agent(
    stance: emotional_stance.EmotionalStance,
    reasoning_key: str = 'PersonBySituation',
    observation_key: str = observation.DEFAULT_OBSERVATION_COMPONENT_KEY,
) -> entity_agent.EntityAgent:
  return entity_agent.EntityAgent(
      'Alice',
      _Act(),
      {
          reasoning_key: constant.Constant('Alice is at a busy cafe.'),
          observation_key: constant.Constant('Bob took her seat.'),
          'stance': stance,
      },
  )


def _stance(
    model: _ScriptedModel, **kwargs: Any
) -> emotional_stance.EmotionalStance:
  return emotional_stance.EmotionalStance(
      model=model, name='Alice', emotion_options=_EMOTIONS, **kwargs
  )


class EmotionalStanceTest(unittest.TestCase):

  def test_returns_the_chosen_emotion_and_selected_context(self):
    model = _ScriptedModel('Anger')
    self.assertEqual(
        _agent(_stance(model)).act(),
        f'{_LABEL}:\nAnger\nKey context:\nAlice saw Bob take her seat.\n',
    )

  def test_offers_every_emotion_after_the_reasoning(self):
    model = _ScriptedModel('Fear')
    _agent(_stance(model)).act()
    (prompt,) = model.choice_prompts
    self.assertIn(
        "Alice's situational reasoning:\nAlice is at a busy cafe.", prompt
    )
    for emotion in _EMOTIONS:
      self.assertRegex(prompt, rf'\([a-z]\) {emotion}\n')

  def test_selection_prompt_uses_observations_emotion_and_count(self):
    model = _ScriptedModel('Calm')
    _agent(_stance(model, num_observations_to_select=3)).act()
    (prompt,) = model.text_prompts
    self.assertIn(
        "Alice's recent observations and memories:\nBob took her seat.", prompt
    )
    self.assertIn('Select the 3 most important', prompt)
    self.assertIn("why Alice feels 'Calm'", prompt)

  def test_reads_custom_component_keys(self):
    model = _ScriptedModel('Joy')
    stance = _stance(
        model,
        reasoning_component_key='reasoning',
        observation_component_key='observations',
    )
    _agent(stance, 'reasoning', 'observations').act()
    self.assertIn('Alice is at a busy cafe.', model.choice_prompts[0])
    self.assertIn('Bob took her seat.', model.text_prompts[0])

  def test_logs_the_emotion_and_selected_observations(self):
    stance = _stance(_ScriptedModel('Anger'))
    logs = []
    stance.set_logging_channel(logs.append)
    _agent(stance).act()
    (log,) = logs
    self.assertEqual(log['Key'], "Alice's Emotional Stance")
    self.assertEqual(log['Value'], 'Anger')
    self.assertEqual(
        log['Selected Observations'], 'Alice saw Bob take her seat.'
    )
    self.assertIsInstance(log['Prompt'], list)

  def test_state_is_empty(self):
    stance = _stance(_ScriptedModel('Joy'))
    stance.set_state({'ignored': 'value'})
    self.assertEqual(stance.get_state(), {})


if __name__ == '__main__':
  unittest.main()
