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

"""Tests for the haggling game master."""

from absl.testing import absltest
from examples.games.haggling import sequential_bargain_game_master
from concordia.associative_memory import basic_associative_memory
from concordia.language_model import no_language_model
from concordia.typing import entity as entity_lib
import numpy as np


class _NoTextModel(no_language_model.NoLanguageModel):
  """Raises if it is asked to write text."""

  def sample_text(self, prompt: str, **kwargs) -> str:
    raise AssertionError(f'Unexpected request for text: {prompt}')


class SequentialBargainGameMasterTest(absltest.TestCase):

  def test_does_not_invent_observations(self):
    """Without a queued observation, the player should observe nothing."""
    game_master = sequential_bargain_game_master.SequentialBargainGameMaster(
        params={
            'name': 'decision rules',
            'buyer_name': 'Alice',
            'seller_name': 'Bob',
        },
    ).build(
        model=_NoTextModel(),
        memory_bank=basic_associative_memory.AssociativeMemoryBank(
            sentence_embedder=lambda _: np.ones(3)
        ),
    )
    observation = game_master.act(
        entity_lib.ActionSpec(
            call_to_action=(
                'What is the current situation faced by Alice? What do they now'
                ' observe? Only include information of which they are aware.'
            ),
            output_type=entity_lib.OutputType.MAKE_OBSERVATION,
        )
    )
    self.assertEmpty(observation.strip())


if __name__ == '__main__':
  absltest.main()
