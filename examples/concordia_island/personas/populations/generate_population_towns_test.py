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

"""Dry-run rosters for the 1000-resident town settings (sim/towns).

Each *_1000 setting in generate_population.TOWN_SETTINGS is checked against
the TownSpec and the sim/locations.py preset of the same name. A setting whose
TownSpec is not registered in sim/towns.TOWNS is skipped with a message.
"""

import collections
import random

from absl.testing import absltest
from absl.testing import parameterized
from examples.concordia_island.personas import census_names
from examples.concordia_island.personas.populations import generate_population
from examples.concordia_island.sim import locations
from examples.concordia_island.sim import town_presets
from examples.concordia_island.sim import towns


def _registered(setting):
  return any(spec.name == setting for spec in towns.TOWNS)


class TownRosterTest(parameterized.TestCase):

  @parameterized.parameters(*sorted(generate_population.TOWN_SETTINGS))
  def test_dry_run_matches_town(self, setting):
    if not _registered(setting):
      self.skipTest(
          f'{setting}: no TownSpec named {setting!r} in sim/towns.TOWNS yet.'
      )
    spec = generate_population.town_spec(setting)
    agents = generate_population.generate_population(
        model=None, num_agents=1000, setting=setting, seed=7
    )
    roster = generate_population.build_roster(
        agents, setting=setting, seed=7, dry_run=True
    )
    meta = roster['metadata']
    self.assertEqual(meta['setting_preset'], spec.name)
    self.assertEqual(meta['location_name'], spec.display_name)
    self.assertEqual(meta['context'], spec.intro.strip())
    self.assertLen(agents, 1000)
    self.assertLen({a['name'] for a in agents}, 1000)

    preset = locations.SETTING_PRESETS[spec.name]
    downtown_workplaces = town_presets.WORKPLACE_ROLE_IDS & {
        p.id for p in spec.downtown
    }
    tier_of = {b.id: b.tier for b in spec.buildings}
    for a in agents:
      building, _, unit = a['home_place'].rpartition('_unit_')
      self.assertIn(building, preset.buildings, a)
      self.assertBetween(
          int(unit), 1, preset.buildings[building]['num_units']
      )
      self.assertIn(a['work_place'], preset.public_locations, a)
      self.assertIn(a['work_place'], downtown_workplaces, a)
      self.assertEqual(
          a['neighborhood'],
          town_presets.neighborhood_for_home(spec, a['home_place']),
      )
      cfg = generate_population.TOWN_SETTINGS[setting]
      labels = cfg.get('ethnicity_labels')
      self.assertIn(
          a['ethnicity'], set(labels.values()) if labels else cfg['ethnicities']
      )
      # Couples are paired within a tier, so this holds for partners too.
      self.assertEqual(tier_of[building], a['economic_class'], a)
      if 'partner_idx' in a:
        partner = agents[a['partner_idx']]
        self.assertEqual(partner['home_place'], a['home_place'])
        self.assertEqual(partner['economic_class'], a['economic_class'])

    self.assertTrue(any('partner_idx' in a for a in agents))
    tiers = collections.Counter(a['economic_class'] for a in agents)
    self.assertEqual(dict(tiers), dict(town_presets.UNITS_PER_TIER))

  def test_island_labels_not_american_and_names_from_census_keys(self):
    setting = 'concordia_island_1000'
    if not _registered(setting):
      self.skipTest(f'{setting}: not in sim/towns.TOWNS yet.')
    labels = generate_population.TOWN_SETTINGS[setting]['ethnicity_labels']
    self.assertEqual(set(labels), set(generate_population.ETHNICITIES))
    self.assertFalse([v for v in labels.values() if 'American' in v])
    agents = generate_population.generate_population(
        model=None, num_agents=1000, setting=setting, seed=11
    )
    # Reproduce the name step with the census keys: names must match, and the
    # stored label must be the mapping of the key used for the name.
    expected = generate_population._assign_demographics(  # pylint: disable=protected-access
        random.Random(11), 1000, setting=setting
    )
    census_names.CensusNameSampler(seed=11).sample_population(expected)
    for got, want in zip(agents, expected, strict=True):
      self.assertEqual(got['name'], want['name'])
      self.assertEqual(got['ethnicity'], labels[want['ethnicity']])
    self.assertFalse([a for a in agents if 'American' in a['ethnicity']])

  def test_relabel_unknown_key_raises(self):
    with self.assertRaisesRegex(ValueError, 'has no label'):
      generate_population.relabel_ethnicities(
          [{'ethnicity': 'Unlisted'}], {'ethnicity_labels': {'A': 'B'}}
      )

  def test_too_many_agents_raises(self):
    setting = next(
        (s for s in generate_population.TOWN_SETTINGS if _registered(s)), None
    )
    if setting is None:
      self.skipTest('No *_1000 TownSpec registered in sim/towns.TOWNS yet.')
    with self.assertRaisesRegex(ValueError, 'has only'):
      generate_population.generate_population(
          model=None, num_agents=1100, setting=setting
      )

  def test_unregistered_town_raises(self):
    with self.assertRaisesRegex(ValueError, 'No TownSpec named'):
      generate_population.town_spec('atlantis_1000')


class CensusNamesTest(absltest.TestCase):

  def test_unknown_ethnicity_raises(self):
    sampler = census_names.CensusNameSampler(seed=0)
    with self.assertRaisesRegex(ValueError, 'No US census name data'):
      sampler.sample_full_name('Malayali', 'woman')
    with self.assertRaisesRegex(ValueError, 'no ethnicity'):
      sampler.sample_population([{'gender': 'man'}])

  def test_every_us_ethnicity_has_names(self):
    sampler = census_names.CensusNameSampler(seed=0)
    for ethnicity in generate_population.ETHNICITIES:
      for gender in ('man', 'woman', 'non-binary'):
        self.assertLen(
            sampler.sample_full_name(ethnicity, gender).split(), 2
        )

  def test_empty_pool_raises(self):
    sampler = census_names.CensusNameSampler(seed=0)
    with self.assertRaisesRegex(ValueError, 'empty census pool'):
      sampler._weighted_sample([])  # pylint: disable=protected-access


if __name__ == '__main__':
  absltest.main()
