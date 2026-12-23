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

"""Tests for the MarketPlace component."""

import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.components.agent import action_spec_ignored
from concordia.contrib.components.game_master import marketplace
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component


def _market(market_type: str = 'clearing_house') -> marketplace.MarketPlace:
  return marketplace.MarketPlace(
      acting_player_names=['Ada', 'Bo'],
      agents=[
          marketplace.MarketplaceAgent('Ada', 'buyer', 100.0, {}, []),
          marketplace.MarketplaceAgent('Bo', 'seller', 0.0, {'iron': 5}, []),
      ],
      goods=[
          marketplace.Good('metal', 'plain', 'iron', price=7.0),
          marketplace.Good('food', 'plain', 'grain', price=2.0),
      ],
      market_type=market_type,
  )


class MarketPlaceApiTest(absltest.TestCase):

  def test_orders_clear_at_the_midpoint_and_move_goods_and_cash(self):
    market = _market()
    market.place_order('Ada', 'iron', 'bid', 10.0, 2)
    market.place_order('Bo', 'iron', 'ask', 6.0, 3)
    prices, completed, sold = market.clear()
    self.assertTrue(sold)
    self.assertEqual(prices['iron'], 8.0)
    self.assertLen(completed, 1)
    self.assertEqual(market.agent('Ada').inventory['iron'], 2)
    self.assertEqual(market.agent('Bo').inventory['iron'], 3)
    self.assertEqual(market.agent('Ada').cash, 84.0)
    self.assertEqual(market.agent('Bo').cash, 16.0)
    self.assertEqual(
        market.drain_outcomes('Ada'),
        ['You successfully BOUGHT 2 iron at $8.00 each.'],
    )
    self.assertEqual(market.drain_outcomes('Ada'), [])
    self.assertEqual(market.history, [prices])

  def test_books_empty_after_clearing_and_prices_persist(self):
    market = _market()
    market.place_order('Ada', 'iron', 'bid', 9.0, 1)
    market.place_order('Bo', 'iron', 'ask', 7.0, 1)
    first, _, _ = market.clear()
    second, completed, sold = market.clear()
    self.assertFalse(sold)
    self.assertEqual(completed, [])
    self.assertEqual(second['iron'], first['iron'])
    self.assertTrue(math.isnan(second['grain']))

  def test_unaffordable_bids_fail(self):
    market = _market()
    market.agent('Ada').cash = 1.0
    market.place_order('Ada', 'iron', 'bid', 10.0, 2)
    market.place_order('Bo', 'iron', 'ask', 6.0, 3)
    _, completed, _ = market.clear()
    self.assertEqual(completed, [])
    self.assertEqual(market.agent('Bo').inventory['iron'], 5)
    self.assertIn('not have enough cash', market.drain_outcomes('Ada')[0])

  def test_fixed_prices_sell_from_the_market_stock(self):
    market = _market('fixed_prices')
    for good in ('iron', 'grain'):
      market._goods[good].inventory = 4  # pylint: disable=protected-access
    market.place_order('Ada', 'iron', 'bid', 7.0, 3)
    prices, completed, sold = market.clear()
    self.assertTrue(sold)
    self.assertEqual(prices['iron'], 7.0)
    self.assertLen(completed, 1)
    self.assertEqual(market.agent('Ada').inventory['iron'], 3)
    self.assertEqual(market.agent('Ada').cash, 79.0)

  def test_validation(self):
    market = _market()
    with self.assertRaises(KeyError):
      market.place_order('Cy', 'iron', 'bid', 1.0, 1)
    with self.assertRaises(KeyError):
      market.place_order('Ada', 'gold', 'bid', 1.0, 1)
    with self.assertRaises(ValueError):
      market.place_order('Ada', 'iron', 'swap', 1.0, 1)
    with self.assertRaises(ValueError):
      market.place_order('Ada', 'iron', 'bid', 1.0, -1)
    with self.assertRaises(ValueError):
      market.place_order('Ada', 'iron', 'bid', 1.0, 0.5)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaises(ValueError):
      market.place_order('Ada', 'iron', 'bid', float('nan'), 1)


_BID = '{"action": "bid", "good": "iron", "price": 10, "qty": 2}'
_ASK = '{"action": "ask", "good": "iron", "price": 10, "qty": 2}'


class MarketPlaceResolveTest(parameterized.TestCase):
  """Tests that each order in a joint action goes to the player who wrote it."""

  @parameterized.named_parameters(
      dict(
          testcase_name='one_order_each',
          actions={'Ada': _BID, 'Bo': _ASK},
          expected_orders=[('Ada', 'bid'), ('Bo', 'ask')],
      ),
      dict(
          testcase_name='text_before_the_order',
          actions={'Ada': f'I need iron. {_BID}', 'Bo': f'Selling! {_ASK}'},
          expected_orders=[('Ada', 'bid'), ('Bo', 'ask')],
      ),
      dict(
          testcase_name='player_without_an_order',
          actions={'Ada': 'I will wait.', 'Bo': _BID, 'Cy': _ASK},
          expected_orders=[('Bo', 'bid'), ('Cy', 'ask')],
      ),
      dict(
          testcase_name='player_mentions_a_later_player',
          actions={'Ada': f'I hope Bo sells. {_BID}', 'Bo': _ASK},
          expected_orders=[('Ada', 'bid'), ('Bo', 'ask')],
      ),
      dict(
          testcase_name='player_quotes_an_earlier_player',
          actions={'Ada': 'Pass.', 'Bo': f'As Ada: said, pass. {_ASK}'},
          expected_orders=[('Bo', 'ask')],
      ),
      dict(
          testcase_name='name_ends_in_period',
          actions={'Ada Jr.': _BID, 'Bo': _ASK},
          expected_orders=[('Ada Jr.', 'bid'), ('Bo', 'ask')],
      ),
      dict(
          testcase_name='name_starts_with_another_name',
          actions={'Ada Lee': _ASK, 'Ada': _BID},
          expected_orders=[('Ada Lee', 'ask'), ('Ada', 'bid')],
      ),
      dict(
          testcase_name='name_ends_with_another_name',
          actions={'Mary Ada': _ASK, 'Ada': _BID},
          expected_orders=[('Mary Ada', 'ask'), ('Ada', 'bid')],
      ),
  )
  def test_orders_belong_to_their_players(self, actions, expected_orders):
    market = marketplace.MarketPlace(
        acting_player_names=list(actions),
        agents=[
            marketplace.MarketplaceAgent(name, 'consumer', 100.0, {}, [])
            for name in actions
        ],
        goods=[marketplace.Good('metal', 'plain', 'iron')],
        components=['observation'],
    )
    joint_action = ' '.join(f'{name}: {text}' for name, text in actions.items())
    mock_observation = mock.create_autospec(
        action_spec_ignored.ActionSpecIgnored, instance=True
    )
    mock_observation.get_pre_act_value.return_value = (
        f'[observation] [putative_event] {joint_action}\n'
    )
    mock_entity = mock.create_autospec(
        entity_component.EntityWithComponents, instance=True
    )
    mock_entity.get_component.return_value = mock_observation
    market.set_entity(mock_entity)

    market.pre_act(
        entity_lib.ActionSpec(
            call_to_action='', output_type=entity_lib.OutputType.RESOLVE
        )
    )

    orders = [(trade['agent'], trade['side']) for trade in market.trade_history]
    self.assertCountEqual(orders, expected_orders)


if __name__ == '__main__':
  absltest.main()
