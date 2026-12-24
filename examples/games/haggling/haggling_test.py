# Copyright 2024 DeepMind Technologies Limited.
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

"""Holistic tests for haggling using puppet agents.

These tests run the full simulation with puppet agents (no LLM) to verify
that the simulation completes and scoring logic works correctly end-to-end.
"""

import random
import re
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from examples.games.haggling import simulation
from examples.games.haggling.configs import puppet as puppet_config
from examples.games.haggling.configs import vegbrooke_stubborn
from concordia.language_model import no_language_model
import numpy as np


def _mock_embedder(text: str) -> np.ndarray:
  del text
  return np.ones(3)


class _FirstChoiceRandom(random.Random):
  """Always picks the first choice, which makes the focal player the buyer."""

  def choice(self, seq):
    return seq[0]


class _FixedOfferModel(no_language_model.NoLanguageModel):
  """Proposes a fixed price and fails if asked to accept or reject."""

  def __init__(self, price: str):
    super().__init__()
    self._price = price

  def sample_choice(self, prompt, responses, *, seed=None):
    if re.search(r"\(\w\) accept\n", prompt):
      raise AssertionError("The scripted seller asked the language model.")
    options = re.findall(rf"\((\w)\) {self._price}\n", prompt)
    index = responses.index(options[-1]) if options else 0
    return index, responses[index], {}


class HagglingTest(parameterized.TestCase):
  """Tests using puppet agents for fast, deterministic verification."""

  def test_simulation_runs_to_completion(self):
    """Verifies that the simulation runs correctly with puppet agents."""
    model = no_language_model.NoLanguageModel()
    result = simulation.run_simulation(
        config=puppet_config,
        model=model,
        embedder=_mock_embedder,
    )

    self.assertIsNotNone(result)
    self.assertIn("joint_action", result)
    self.assertIn("scores", result)
    self.assertIn("players", result)
    self.assertIn("pairs", result)
    self.assertIsInstance(result["joint_action"], dict)
    self.assertIsInstance(result["scores"], dict)

  def test_puppets_propose_and_accept_with_their_configured_prompts(self):
    """Runs the bundled puppet trade using its role-specific responses."""
    model = no_language_model.NoLanguageModel()
    result = simulation.run_simulation(
        config=puppet_config,
        model=model,
        embedder=_mock_embedder,
    )

    self.assertIsNotNone(result)
    self.assertLen(result["pairs"], 1)
    buyer, seller = result["pairs"][0]
    self.assertEqual(
        result["joint_action"], {buyer: "3 coins", seller: "accept"}
    )

  @parameterized.parameters(
      ("1 coin", "reject"),
      ("2 coins", "reject"),
      ("3 coins", "reject"),
      ("4 coins", "accept"),
      ("5 coins", "reject"),
  )
  def test_stubborn_seller_only_accepts_four_coins(self, offer, response):
    people = ["Alice", "Bob"]
    with mock.patch.object(
        simulation,
        "sample_parameters",
        return_value=(people, _FirstChoiceRandom(0)),
    ):
      result = simulation.run_simulation(
          config=vegbrooke_stubborn,
          model=_FixedOfferModel(offer),
          embedder=_mock_embedder,
      )

    self.assertIsNotNone(result)
    self.assertEqual(result["pairs"], [("Alice", "Bob")])
    self.assertEqual(result["joint_action"], {"Alice": offer, "Bob": response})

  def test_scores_are_valid(self):
    """Tests that computed scores are valid numbers."""
    model = no_language_model.NoLanguageModel()
    result = simulation.run_simulation(
        config=puppet_config,
        model=model,
        embedder=_mock_embedder,
    )

    self.assertIsNotNone(result)
    for score in result["scores"].values():
      self.assertIsInstance(score, float)
      self.assertGreaterEqual(score, -10)
      self.assertLessEqual(score, 10)


if __name__ == "__main__":
  absltest.main()
