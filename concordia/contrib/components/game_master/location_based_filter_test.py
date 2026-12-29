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

"""Tests for the location-based observability filter."""

import unittest
from unittest import mock

from concordia.contrib.components.game_master import location_based_filter
from concordia.language_model import language_model


class LocationBasedFilterTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.model = mock.create_autospec(
        language_model.LanguageModel, instance=True
    )
    self.filter = location_based_filter.LocationBasedFilter(
        model=self.model, entity_names=['Alice', 'Bob', 'Clara']
    )

  def test_observation_requires_two_known_matching_locations(self):
    self.assertFalse(self.filter.can_observe('Alice', 'Bob'))

    self.filter.update_locations({'Alice': 'Library', 'Bob': 'Library'})
    self.assertTrue(self.filter.can_observe('Alice', 'Bob'))
    self.assertFalse(self.filter.can_observe('Alice', 'Clara'))
    self.assertFalse(self.filter.can_observe('Clara', 'Alice'))

  def test_moving_an_entity_replaces_previous_location_membership(self):
    self.filter.update_locations({'Alice': 'Library', 'Bob': 'Library'})
    self.filter.update_locations({'Alice': 'Library', 'Bob': 'Garden'})

    self.assertFalse(self.filter.can_observe('Alice', 'Bob'))
    self.assertEqual(self.filter.get_entities_at_location('Library'), {'Alice'})
    self.assertEqual(self.filter.get_entities_at_location('Garden'), {'Bob'})

  def test_callers_cannot_change_membership_through_input_or_result(self):
    locations = {'Alice': 'Library', 'Bob': 'Library'}
    self.filter.update_locations(locations)
    locations['Alice'] = 'Garden'
    self.filter.get_entities_at_location('Library').clear()

    self.assertTrue(self.filter.can_observe('Alice', 'Bob'))
    self.assertEqual(
        self.filter.get_entities_at_location('Library'), {'Alice', 'Bob'}
    )

  def test_post_act_tracks_known_entities_across_scenes(self):
    self.filter.post_act(
        '--- SCENE: Library (morning) ---\n'
        '**Present:** Alice, Bob and a visitor\n'
        '--- SCENE: Garden (morning) ---\n'
        '**Present:** clara\n'
    )

    self.assertEqual(
        self.filter.get_entities_at_location('Library'), {'Alice', 'Bob'}
    )
    self.assertEqual(self.filter.get_location('Clara'), 'Garden')

  def test_post_act_without_scene_information_preserves_locations(self):
    self.filter.update_locations({'Alice': 'Library'})
    self.filter.post_act('The clock strikes noon.')

    self.assertEqual(self.filter.get_location('Alice'), 'Library')

  def test_restoring_state_rebuilds_membership_and_removes_stale_entries(self):
    self.filter.update_locations({'Alice': 'Library', 'Bob': 'Library'})
    saved_state = self.filter.get_state()
    self.filter.update_locations({'Alice': 'Garden', 'Clara': 'Garden'})

    self.filter.set_state(saved_state)

    self.assertTrue(self.filter.can_observe('Alice', 'Bob'))
    self.assertIsNone(self.filter.get_location('Clara'))
    self.assertEqual(
        self.filter.get_entities_at_location('Library'), {'Alice', 'Bob'}
    )
    self.assertEqual(self.filter.get_entities_at_location('Garden'), set())

  def test_filters_out_unwitnessed_scenes_without_calling_the_model(self):
    narrative = (
        '--- SCENE: Library (morning) ---\n'
        '**Present:** Alice and Bob\n'
        'Alice opens the atlas and shows Bob the route to the lighthouse.\n'
        '--- SCENE: Garden (morning) ---\n'
        '**Present:** Clara\n'
        'Clara hides the key under a flowerpot.\n'
    )
    self.filter.post_act(narrative)

    result = self.filter.filter_narrative_for_entity(narrative, 'Alice')

    self.assertIn('route to the lighthouse', result)
    self.assertNotIn('Garden', result)
    self.assertNotIn('flowerpot', result)
    self.model.sample_text.assert_not_called()

  def test_model_fallback_removes_multiline_thinking_from_response(self):
    self.filter.update_locations({'Alice': 'Library'})
    self.model.sample_text.return_value = (
        '<thinking>Check the location.\nKeep only the library.</thinking>\n'
        'Alice reads a book.'
    )

    result = self.filter.filter_narrative_for_entity(
        'Alice reads a book. Clara waters the garden.', 'Alice'
    )

    self.model.sample_text.assert_called_once()
    self.assertEqual(result, 'Alice reads a book.')


if __name__ == '__main__':
  unittest.main()
