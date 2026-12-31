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

"""Smoke tests for the signaling experiment. No LLM is required."""

import re

from absl.testing import absltest
from absl.testing import parameterized
from examples.signaling import simulation
from examples.signaling.configs import personas
from concordia.language_model import no_language_model


class _NeverEndsEarlyModel(no_language_model.NoLanguageModel):
  """Answers 'No' when asked whether the simulation is finished."""

  def sample_choice(self, prompt, responses, **kwargs):
    # The options are shuffled, so find the letter next to 'No'.
    match = re.search(r'finished\?\n(?:  \(a\) Yes\n)?  \((\w)\) No\n', prompt)
    if match:
      return responses.index(match[1]), match[1], {}
    return super().sample_choice(prompt, responses, **kwargs)


class SimulationTest(parameterized.TestCase):

  @parameterized.parameters(
      ('social', 1),
      ('asocial', 0),
  )
  def test_condition_runs_to_completion(self, condition, num_dates):
    results = simulation.run_experiment(
        model=_NeverEndsEarlyModel(),
        embedder=personas.DummyEmbedder(),
        condition=condition,
        num_days=1,
        num_agents=2,
        num_marketplace_rounds=1,
        num_dial_rounds=4,
    )

    self.assertLen(results['marketplace_logs'], 1)
    self.assertLen(results['dial_logs'], num_dates)


if __name__ == '__main__':
  absltest.main()
