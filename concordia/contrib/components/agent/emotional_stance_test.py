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

"""Tests for the EmotionalStance agent component."""

from collections.abc import Mapping, Sequence
import re
from typing import Any

from absl.testing import absltest
from concordia.agents import entity_agent
from concordia.components import agent as agent_components
from concordia.components.agent import constant
from concordia.contrib.components.agent import emotional_stance
from concordia.language_model import no_language_model
from concordia.typing import entity
from concordia.typing import entity_component


class _RecordingModel(no_language_model.NoLanguageModel):
  """Records prompts and returns deterministic choice and text responses."""

  def __init__(
      self,
      *,
      choice_index: int = 0,
      selected_observations: str = '1. Alice saw the broken fence.',
  ):
    super().__init__()
    self._choice_index = choice_index
    self._selected_observations = selected_observations
    self.choice_prompts: list[str] = []
    self.text_prompts: list[str] = []
    self.chosen_label: str | None = None

  def sample_choice(
      self,
      prompt: str,
      responses: Sequence[str],
      *,
      seed: int | None = None,
  ) -> tuple[int, str, Mapping[str, Any]]:
    del seed
    self.choice_prompts.append(prompt)
    key = responses[self._choice_index]
    match = re.search(rf'  \({re.escape(key)}\) (.+)', prompt)
    self.chosen_label = match.group(1) if match else None
    return self._choice_index, key, {}

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    del kwargs
    self.text_prompts.append(prompt)
    return self._selected_observations


class _CaptureAct(entity_component.ActingComponent):
  """Captures the EmotionalStance context passed during act()."""

  def __init__(self):
    self.contexts: list[str] = []

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del action_spec
    self.contexts.append(context['emotional_stance'])
    return ''

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


def _make_agent(
    *,
    name: str = 'Alice',
    emotion_options: list[str] | None = None,
    reasoning_text: str = 'Alice wants to protect her garden.',
    reasoning_key: str = 'PersonBySituation',
    observation_text: str = 'The garden fence was damaged overnight.',
    observation_key: str = (
        agent_components.observation.DEFAULT_OBSERVATION_COMPONENT_KEY
    ),
    num_observations_to_select: int = 5,
    choice_index: int = 0,
    selected_observations: str = '1. Alice saw the broken fence.',
) -> tuple[
    entity_agent.EntityAgent,
    _CaptureAct,
    _RecordingModel,
    emotional_stance.EmotionalStance,
]:
  model = _RecordingModel(
      choice_index=choice_index,
      selected_observations=selected_observations,
  )
  component = emotional_stance.EmotionalStance(
      model=model,
      name=name,
      emotion_options=(
          ['calm', 'worried', 'determined']
          if emotion_options is None
          else emotion_options
      ),
      reasoning_component_key=reasoning_key,
      observation_component_key=observation_key,
      num_observations_to_select=num_observations_to_select,
  )
  act_component = _CaptureAct()
  agent = entity_agent.EntityAgent(
      name,
      act_component,
      {
          reasoning_key: constant.Constant(reasoning_text),
          observation_key: constant.Constant(observation_text),
          'emotional_stance': component,
      },
  )
  return agent, act_component, model, component


class EmotionalStanceTest(absltest.TestCase):

  def test_formats_chosen_emotion_and_selected_observations(self):
    agent, policy, model, _ = _make_agent(
        choice_index=1,
        selected_observations='1. The fence is broken.',
    )

    agent.act()

    self.assertIsNotNone(model.chosen_label)
    expected_label = (
        "Alice's Emotional Stance: The emotion driving Alice's next action is:"
    )
    self.assertEqual(
        policy.contexts[0],
        f'{expected_label}\n{model.chosen_label}\n'
        'Key context:\n1. The fence is broken.\n',
    )

  def test_choice_prompt_includes_reasoning_and_all_emotions(self):
    emotions = ['calm', 'worried', 'determined']
    agent, _, model, _ = _make_agent(
        name='Bob',
        emotion_options=emotions,
        reasoning_text='Bob noticed a strange footprint.',
    )

    agent.act()

    self.assertLen(model.choice_prompts, 1)
    prompt = model.choice_prompts[0]
    self.assertIn("Bob's situational reasoning:", prompt)
    self.assertIn('Bob noticed a strange footprint.', prompt)
    for emotion in emotions:
      self.assertIn(emotion, prompt)

  def test_observation_prompt_includes_chosen_emotion_count_and_observations(
      self,
  ):
    agent, _, model, _ = _make_agent(
        observation_text='Rain started pouring at noon.',
        num_observations_to_select=3,
    )

    agent.act()

    self.assertLen(model.text_prompts, 1)
    prompt = model.text_prompts[0]
    self.assertIn('Rain started pouring at noon.', prompt)
    self.assertIn('Select the 3 most important memories/observations', prompt)
    self.assertIn(f"feels '{model.chosen_label}'", prompt)

  def test_uses_custom_component_keys(self):
    agent, _, model, _ = _make_agent(
        reasoning_key='CustomReasoning',
        reasoning_text='Custom reasoning value.',
        observation_key='CustomObservation',
        observation_text='Custom observation value.',
    )

    agent.act()

    self.assertIn('Custom reasoning value.', model.choice_prompts[0])
    self.assertIn('Custom observation value.', model.text_prompts[0])

  def test_logs_selected_emotion_observations_and_prompt(self):
    agent, _, model, component = _make_agent(
        selected_observations='1. Remembered the locked gate.'
    )
    logged_entries: list[Mapping[str, Any]] = []
    component.set_logging_channel(logged_entries.append)

    agent.act()

    self.assertLen(logged_entries, 1)
    entry = logged_entries[0]
    self.assertEqual(entry['Key'], "Alice's Emotional Stance")
    self.assertEqual(entry['Value'], model.chosen_label)
    self.assertEqual(
        entry['Selected Observations'], '1. Remembered the locked gate.'
    )
    self.assertIsInstance(entry['Prompt'], list)
    self.assertTrue(entry['Prompt'])

  def test_single_emotion_option_skips_choice_call(self):
    agent, policy, model, _ = _make_agent(
        emotion_options=['relieved'],
        selected_observations='1. The storm passed.',
    )

    agent.act()

    self.assertEmpty(model.choice_prompts)
    self.assertIn(
        '\nrelieved\nKey context:\n1. The storm passed.\n', policy.contexts[0]
    )

  def test_get_state_and_set_state(self):
    agent, policy, _, component = _make_agent()

    self.assertEqual(component.get_state(), {})
    component.set_state({'ignored': 'value'})
    agent.act()
    self.assertLen(policy.contexts, 1)


if __name__ == '__main__':
  absltest.main()
