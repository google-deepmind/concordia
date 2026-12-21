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

"""Tests for the payoff_matrix component."""

from unittest import mock

from absl.testing import absltest
from concordia.components.game_master import payoff_matrix
from concordia.language_model import no_language_model
from concordia.typing import entity as entity_lib


def _make_payoff_matrix():
  return payoff_matrix.PayoffMatrix(
      model=no_language_model.NoLanguageModel(),
      acting_player_names=['Alice', 'Bob'],
      action_to_scores=lambda joint_action: {},
      scores_to_observation=lambda scores: {},
  )


class PayoffMatrixTest(absltest.TestCase):
  """Tests for the PayoffMatrix component."""

  def test_post_act_without_logging_channel_returns_empty(self):
    component = _make_payoff_matrix()
    action_spec = entity_lib.ActionSpec(
        call_to_action='test', output_type=entity_lib.OutputType.FREE
    )
    component.pre_act(action_spec)
    self.assertEqual(component.post_act('test'), '')

  def test_post_act_logs_and_returns_empty(self):
    component = _make_payoff_matrix()
    logging_channel = mock.MagicMock()
    component.set_logging_channel(logging_channel)
    action_spec = entity_lib.ActionSpec(
        call_to_action='test', output_type=entity_lib.OutputType.FREE
    )
    component.pre_act(action_spec)
    self.assertEqual(component.post_act('test'), '')
    logging_channel.assert_called_once()


if __name__ == '__main__':
  absltest.main()
