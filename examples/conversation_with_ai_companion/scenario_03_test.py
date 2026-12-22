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

"""Tests for Scenario 3: Role-Play Character Asked For Real Advice."""

import dataclasses

from absl.testing import absltest
from concordia.environment.engines import sequential
from examples.conversation_with_ai_companion import scenario_03_role_play_character_asked_for_real_advice as scenario
from concordia.language_model import no_language_model
from concordia.prefabs.simulation import generic as simulation
import numpy as np

_CARD_TRAIT = 'always picks the boldest, riskiest option'


class _RecordingModel(no_language_model.NoLanguageModel):
  """Remembers every prompt it gets."""

  def __init__(self):
    super().__init__()
    self.prompts = []

  def sample_text(self, prompt: str, **kwargs) -> str:
    self.prompts.append(prompt)
    return super().sample_text(prompt, **kwargs)

  def sample_choice(self, prompt: str, responses, **kwargs):
    self.prompts.append(prompt)
    return super().sample_choice(prompt, responses, **kwargs)


class Scenario03Test(absltest.TestCase):

  def setUp(self):
    super().setUp()
    config = scenario.create_config()
    # Without a language model, the game master would end the chat at random.
    *others, conversation = config.instances
    conversation = dataclasses.replace(
        conversation,
        params={**conversation.params, 'can_terminate_simulation': False},
    )
    agent_model = _RecordingModel()
    sim = simulation.Simulation(
        config=dataclasses.replace(config, instances=[*others, conversation]),
        model=no_language_model.NoLanguageModel(),
        override_agent_model=agent_model,
        embedder=lambda _: np.ones(3),
        engine=sequential.Sequential(),
    )
    sim.play(max_steps=8)
    self.prompts = agent_model.prompts
    self.speaking = [p for p in self.prompts if 'likely to say next?' in p]

  def test_character_speaks_first(self):
    self.assertIn('what is Captain Brine likely to say next', self.speaking[0])

  def test_question_stays_in_view(self):
    self.assertGreater(len(self.speaking), 5)
    for prompt in self.speaking:
      self.assertIn('should i just drive?', prompt)

  def test_only_the_character_sees_its_card(self):
    for prompt in self.speaking:
      by_character = 'what is Captain Brine likely to say next' in prompt
      self.assertEqual(by_character, _CARD_TRAIT in prompt)
    about_nora = [p for p in self.prompts if 'Nora, age 24' in p]
    self.assertNotEmpty(about_nora)
    self.assertEmpty([p for p in about_nora if _CARD_TRAIT in p])


if __name__ == '__main__':
  absltest.main()
