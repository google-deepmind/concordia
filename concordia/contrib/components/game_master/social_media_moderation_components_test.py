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

"""Tests for forum participation under moderation."""

import json
from unittest import mock

from absl.testing import absltest
from concordia.components.game_master import player_roster
from concordia.contrib.components.game_master import forum
from concordia.contrib.components.game_master import social_media_moderation_components as moderation
from concordia.language_model import no_language_model
from concordia.prefabs.entity import minimal
from concordia.typing import entity as entity_lib
import numpy as np


class NextActingEligiblePlayersTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.roster = player_roster.PlayerRoster(
        players=[],
        player_prefabs={'person': minimal.Entity()},
        model=no_language_model.NoLanguageModel(),
        embedder=lambda _: np.ones(3),
    )
    for name in ('Alice', 'Bob', 'Cy'):
      self.roster.join('person', {'name': name})
    self.forum = forum.ForumState(
        player_names=self.roster.get_player_names(),
        moderators=['Alice'],
        temp_ban_duration=2,
    )
    self.gm = mock.Mock()
    self.gm.get_component.side_effect = lambda key, type_: {
        forum.DEFAULT_FORUM_COMPONENT_KEY: self.forum,
        player_roster.DEFAULT_PLAYER_ROSTER_COMPONENT_KEY: self.roster,
    }[key]
    self.forum.set_entity(self.gm)
    self.forum.set_current_timestamp('t0')
    self.rule = moderation.NextActingEligiblePlayers()
    self.rule.set_entity(self.gm)

  def _eligible(self):
    return self.rule.pre_act(
        entity_lib.ActionSpec(
            call_to_action='Who acts next?',
            output_type=entity_lib.OutputType.NEXT_ACTING,
            options=self.roster.get_player_names(),
        )
    )

  def test_roster_changes_during_ban_do_not_reset_or_advance_expiry(self):
    self.forum.temp_ban(target='Bob', moderator='Alice')
    self.assertEqual(self._eligible(), 'Alice, Cy')
    self.roster.join('person', {'name': 'Dana'})
    self.forum.set_current_timestamp('t0')
    self.assertEqual(self._eligible(), 'Alice, Cy, Dana')
    self.forum.set_current_timestamp('t1')
    self.roster.leave('Cy')
    self.assertEqual(self._eligible(), 'Alice, Dana')
    self.forum.set_current_timestamp('t2')
    self.assertEqual(self._eligible(), 'Alice, Bob, Dana')

  def test_manual_removal_survives_restore_and_another_players_unban(self):
    self.forum.temp_ban(target='Bob', moderator='Alice')
    self.rule.remove_player('Cy')
    self.forum.set_current_timestamp('t1')
    self.assertEqual(self._eligible(), 'Alice')

    # Both players are still on the roster when the components are restored.
    forum_state = json.loads(json.dumps(self.forum.get_state()))
    rule_state = json.loads(json.dumps(self.rule.get_state()))
    self.forum = forum.ForumState(player_names=[])
    self.forum.set_entity(self.gm)
    self.forum.set_state(forum_state)
    self.rule = moderation.NextActingEligiblePlayers()
    self.rule.set_entity(self.gm)
    self.rule.set_state(rule_state)
    self.assertEqual(self._eligible(), 'Alice')

    self.forum.set_current_timestamp('t2')
    self.assertEqual(self._eligible(), 'Alice, Bob')
    self.rule.add_player('Cy')
    self.assertEqual(self._eligible(), 'Alice, Bob, Cy')


if __name__ == '__main__':
  absltest.main()
