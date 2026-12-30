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

"""Tests for the two-stage persona generator."""

from typing import Any

from absl.testing import absltest
from concordia.contrib.persona_generators import two_stage_persona_generator
from concordia.language_model import no_language_model


class _EpisodesModel(no_language_model.NoLanguageModel):
  """Returns episodes surrounded by delimiters."""

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    del kwargs
    if 'formative episodes' in prompt:
      return '***\nShe fell.\n***\nShe won.\n***\n'
    return ''


class TwoStagePersonaGeneratorTest(absltest.TestCase):

  def test_blank_episodes_are_dropped(self):
    generator = two_stage_persona_generator.TwoStagePersonaGenerator(
        _EpisodesModel()
    )
    episodes = generator._generate_backstory_episodes('Alice')  # pylint: disable=protected-access
    self.assertEqual(episodes, ['She fell.', 'She won.'])


if __name__ == '__main__':
  absltest.main()
