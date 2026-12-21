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

"""Tests for personas/wikidata_names.py.

Most tests use a tiny in-memory fixture with obviously synthetic tokens so the
assertions do not depend on the committed Wikidata snapshots; the last test
checks that the committed snapshots load and can name a 1000-person town.
"""

import collections
import copy
import os
import tempfile

from absl.testing import absltest
from examples.concordia_island.personas import wikidata_names


def _fixture():
  return {
      'metadata': {'source': 'test fixture'},
      'pools': {
          'local': {
              'given_names': {
                  'female': {'Fa': 9, 'Fb': 1},
                  'male': {'Ma': 3, 'Mb': 1},
              },
              'family_names': {'Sa': 1, 'Sb': 1},
          },
          'broad': {
              'given_names': {
                  'female': {'Fc': 1},
                  'male': {'Mc': 1},
              },
              'family_names': {'Sc': 1},
          },
      },
      'real_full_names': [],
  }


def _given(name):
  return name.split(' ', 1)[0]


def _family(name):
  return name.split(' ', 1)[1]


class WikidataNameSamplerTest(absltest.TestCase):

  def test_given_names_weighted_by_counts(self):
    sampler = wikidata_names.WikidataNameSampler(
        _fixture(), seed=0, pools=['local']
    )
    counts = collections.Counter(
        _given(sampler.sample_full_name('woman')) for _ in range(4000)
    )
    self.assertEqual(set(counts), {'Fa', 'Fb'})
    self.assertAlmostEqual(counts['Fa'] / 4000, 0.9, delta=0.03)
    men = collections.Counter(
        _given(sampler.sample_full_name('man')) for _ in range(4000)
    )
    self.assertEqual(set(men), {'Ma', 'Mb'})
    self.assertAlmostEqual(men['Ma'] / 4000, 0.75, delta=0.03)

  def test_pool_shares_top_up(self):
    sampler = wikidata_names.WikidataNameSampler(
        _fixture(), seed=1, pools=['local', 'broad'], pool_shares=[0.8, 0.2]
    )
    families = collections.Counter(
        _family(sampler.sample_full_name('man')) for _ in range(5000)
    )
    self.assertAlmostEqual(families['Sc'] / 5000, 0.2, delta=0.03)
    self.assertAlmostEqual(families['Sa'] / 5000, 0.4, delta=0.03)

  def test_non_binary_uses_both_sexes(self):
    sampler = wikidata_names.WikidataNameSampler(
        _fixture(), seed=2, pools=['local']
    )
    given = {
        _given(sampler.sample_full_name('non-binary')) for _ in range(500)
    }
    self.assertEqual(given, {'Fa', 'Fb', 'Ma', 'Mb'})

  def test_population_names_unique_and_exhaustion_raises(self):
    sampler = wikidata_names.WikidataNameSampler(
        _fixture(), seed=3, pools=['local']
    )
    # 2 female given x 2 family = 4 possible female names.
    agents = [{'gender': 'woman'} for _ in range(4)]
    sampler.sample_population(agents)
    names = [a['name'] for a in agents]
    self.assertLen(set(names), 4)
    with self.assertRaisesRegex(ValueError, 'no unused, non-real name'):
      sampler.sample_full_name('woman', used_names=set(names))

  def test_rejects_real_full_names(self):
    fixture = _fixture()
    fixture['real_full_names'] = ['FA SA', 'Fa Sb', 'Fb Sa']
    sampler = wikidata_names.WikidataNameSampler(
        fixture, seed=4, pools=['local']
    )
    for _ in range(300):
      self.assertEqual(sampler.sample_full_name('woman'), 'Fb Sb')
    self.assertTrue(sampler.is_real_full_name('fa sa'))

  def test_only_real_names_left_raises(self):
    fixture = _fixture()
    fixture['real_full_names'] = ['Fa Sa', 'Fa Sb', 'Fb Sa', 'Fb Sb']
    sampler = wikidata_names.WikidataNameSampler(
        fixture, seed=5, pools=['local']
    )
    with self.assertRaisesRegex(ValueError, 'matched real people'):
      sampler.sample_full_name('woman', max_attempts=50)

  def test_empty_pool_raises(self):
    fixture = _fixture()
    fixture['pools']['local']['family_names'] = {}
    with self.assertRaisesRegex(ValueError, 'family name pool is empty'):
      wikidata_names.WikidataNameSampler(fixture, pools=['local'])
    fixture = _fixture()
    fixture['pools']['local']['given_names']['female'] = {'Fa': 0}
    with self.assertRaisesRegex(ValueError, 'female given name pool is empty'):
      wikidata_names.WikidataNameSampler(fixture, pools=['local'])

  def test_bad_configuration_raises(self):
    with self.assertRaisesRegex(ValueError, 'unknown pools'):
      wikidata_names.WikidataNameSampler(_fixture(), pools=['nowhere'])
    with self.assertRaisesRegex(ValueError, 'pool shares for'):
      wikidata_names.WikidataNameSampler(
          _fixture(), pools=['local'], pool_shares=[0.5, 0.5]
      )
    with self.assertRaisesRegex(ValueError, 'no pools'):
      wikidata_names.WikidataNameSampler({'pools': {}})

  def test_missing_snapshot_raises(self):
    path = os.path.join(tempfile.mkdtemp(), 'missing.json')
    with self.assertRaisesRegex(ValueError, 'does not exist'):
      wikidata_names.WikidataNameSampler(path)

  def test_fixture_not_mutated(self):
    fixture = _fixture()
    before = copy.deepcopy(fixture)
    wikidata_names.WikidataNameSampler(fixture, pools=['local', 'broad'])
    self.assertEqual(fixture, before)

  def test_committed_snapshots_name_a_town(self):
    for path, pools, shares in (
        (wikidata_names.KERALA_SNAPSHOT, ['kerala_born'], [1.0]),
        (
            wikidata_names.LAGOS_SNAPSHOT,
            ['lagos_born', 'nigeria_citizens'],
            [0.75, 0.25],
        ),
    ):
      with self.subTest(os.path.basename(path)):
        snapshot = wikidata_names.load_snapshot(path)
        self.assertEqual(snapshot['metadata']['source'], 'Wikidata (CC0 1.0)')
        sampler = wikidata_names.WikidataNameSampler(
            snapshot, seed=42, pools=pools, pool_shares=shares
        )
        agents = [
            {'gender': g} for g in ['man', 'woman'] * 495 + ['non-binary'] * 10
        ]
        sampler.sample_population(agents)
        names = [a['name'] for a in agents]
        self.assertLen(set(names), 1000)
        real = {n.casefold() for n in snapshot['real_full_names']}
        self.assertFalse([n for n in names if n.casefold() in real])


if __name__ == '__main__':
  absltest.main()
