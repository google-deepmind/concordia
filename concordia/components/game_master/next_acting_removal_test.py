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

"""Tests for removing players from the turn-taking components."""

from absl.testing import absltest
from absl.testing import parameterized
from concordia.components.game_master import next_acting
from concordia.language_model import no_language_model
from concordia.typing import entity

_PLAYERS = ('Alice', 'Bob', 'Carol')
_NEXT_ACTING = entity.ActionSpec(
    call_to_action='Who is next?',
    output_type=entity.OutputType.NEXT_ACTING,
    options=_PLAYERS,
)


def _game_master_choice() -> next_acting.NextActing:
  # This model picks at random from the choices it is given.
  model = no_language_model.RandomChoiceLanguageModel()
  return next_acting.NextActing(model=model, player_names=_PLAYERS)


def _random_order() -> next_acting.NextActingInRandomOrder:
  return next_acting.NextActingInRandomOrder(player_names=_PLAYERS)


def _random_order_with_replacement() -> next_acting.NextActingInRandomOrder:
  return next_acting.NextActingInRandomOrder(
      player_names=_PLAYERS, replace=True
  )


def _take_turns(component, num_turns: int) -> list[str]:
  return [component.pre_act(_NEXT_ACTING) for _ in range(num_turns)]


class RemoveActorTest(parameterized.TestCase):

  @parameterized.product(
      make=(
          _game_master_choice,
          _random_order,
          _random_order_with_replacement,
      ),
      removed=_PLAYERS,
      turns_before=(0, 1, 2, 3),
  )
  def test_removed_player_never_acts_again(self, make, removed, turns_before):
    component = make()
    _take_turns(component, turns_before)
    component.remove_actor_from_sequence(removed)
    remaining = set(_PLAYERS) - {removed}
    self.assertEqual(set(_take_turns(component, 60)), remaining)

    # The removal survives a checkpoint.
    restored = make()
    restored.set_state(component.get_state())
    self.assertEqual(set(_take_turns(restored, 60)), remaining)

  @parameterized.parameters(*_PLAYERS)
  def test_random_order_finishes_the_round_without_the_player(self, removed):
    component = _random_order()
    (first,) = _take_turns(component, 1)
    component.remove_actor_from_sequence(removed)
    waiting = set(_PLAYERS) - {first, removed}
    self.assertEqual(set(_take_turns(component, len(waiting))), waiting)

  @parameterized.parameters(*_PLAYERS)
  def test_random_order_keeps_the_active_player(self, removed):
    component = _random_order()
    (active,) = _take_turns(component, 1)
    component.remove_actor_from_sequence(removed)
    self.assertEqual(
        component.get_currently_active_player(),
        None if active == removed else active,
    )

  @parameterized.parameters(_game_master_choice, _random_order)
  def test_unknown_player_raises(self, make):
    with self.assertRaisesRegex(ValueError, 'Mallory'):
      make().remove_actor_from_sequence('Mallory')

  @parameterized.parameters(_game_master_choice, _random_order)
  def test_state_saved_without_player_names_still_loads(self, make):
    component = make()
    state = dict(component.get_state())
    del state['player_names']
    component.set_state(state)
    self.assertEqual(set(_take_turns(component, 60)), set(_PLAYERS))


if __name__ == '__main__':
  absltest.main()
