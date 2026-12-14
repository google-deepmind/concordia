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

"""Samples full names from Wikidata name-frequency snapshots.

Snapshots are written by `personas/name_data/fetch_wikidata_names.py`
(Wikidata, CC0 1.0). Given names are weighted by how many people in the pool
carry them (split by sex) and family names likewise. A snapshot may hold more
than one pool (e.g. people born in Lagos State plus all Nigerian citizens);
the sampler merges the chosen pools, giving each pool a fixed share of the
sampling probability, so a small share lets a broad pool top up a narrow local
one without swamping it.

There are no fallbacks: a missing snapshot, unknown pool, or empty name pool
raises ValueError, and so does running out of unique names.
"""

from collections.abc import Collection, Mapping, Sequence
import json
import os
import random
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
NAME_DATA_DIR = os.path.join(_HERE, 'name_data')
KERALA_SNAPSHOT = os.path.join(NAME_DATA_DIR, 'kerala_wikidata.json')
LAGOS_SNAPSHOT = os.path.join(NAME_DATA_DIR, 'lagos_wikidata.json')

_FEMALE_GENDERS = frozenset({'woman', 'female'})
_MALE_GENDERS = frozenset({'man', 'male'})


def load_snapshot(path: str) -> dict[str, Any]:
  """Reads a snapshot JSON, raising ValueError if it is missing or invalid."""
  if not os.path.exists(path):
    raise ValueError(
        f'Name snapshot {path} does not exist. Create it with: python -m'
        ' examples.concordia_island.personas.name_data.fetch_wikidata_names'
    )
  with open(path, 'r', encoding='utf-8') as f:
    snapshot = json.load(f)
  if not isinstance(snapshot, dict) or not snapshot.get('pools'):
    raise ValueError(f'Name snapshot {path} has no "pools".')
  return snapshot


def _merge(
    tables: Sequence[tuple[Mapping[str, int | float], float]],
) -> list[tuple[str, float]]:
  """Merges (counts, share) tables: each table is scaled to sum to its share."""
  merged: dict[str, float] = {}
  for table, share in tables:
    total = sum(c for c in table.values() if c > 0)
    if not total:
      continue
    for name, count in table.items():
      if count > 0:
        merged[name] = merged.get(name, 0.0) + share * count / total
  return sorted(merged.items())


class WikidataNameSampler:
  """Samples unique '<given> <family>' names from snapshot pools."""

  def __init__(
      self,
      snapshot: str | Mapping[str, Any],
      seed: int = 42,
      pools: Sequence[str] | None = None,
      pool_shares: Sequence[float] | None = None,
  ):
    """Builds the merged name tables.

    Args:
      snapshot: Path to a snapshot JSON, or an already-loaded snapshot dict.
      seed: RNG seed.
      pools: Pool keys to use; default all pools in the snapshot.
      pool_shares: Share of the sampling probability given to each pool (for
        each of the female-given, male-given and family tables). Within a
        pool, names are weighted by their people counts; a name in several
        pools gets the sum. Default: equal shares.

    Raises:
      ValueError: if the snapshot is missing, a pool is unknown, shares do
        not match pools, or any merged name table is empty.
    """
    if isinstance(snapshot, str):
      self._source = snapshot
      snapshot = load_snapshot(snapshot)
    else:
      self._source = '<in-memory snapshot>'
    all_pools = snapshot.get('pools') or {}
    if pools is None:
      pools = list(all_pools)
    if not pools:
      raise ValueError(f'{self._source}: no pools to sample from.')
    unknown = [p for p in pools if p not in all_pools]
    if unknown:
      raise ValueError(
          f'{self._source}: unknown pools {unknown}; available'
          f' {sorted(all_pools)}.'
      )
    if pool_shares is None:
      pool_shares = [1.0 / len(pools)] * len(pools)
    if len(pool_shares) != len(pools):
      raise ValueError(
          f'{len(pool_shares)} pool shares for {len(pools)} pools.'
      )
    if any(s <= 0 for s in pool_shares):
      raise ValueError(f'Pool shares must be positive, got {pool_shares}.')
    self._rng = random.Random(seed)
    chosen = [(all_pools[p], s) for p, s in zip(pools, pool_shares)]
    self._given = {
        sex: _merge([(p.get('given_names', {}).get(sex, {}), s)
                     for p, s in chosen])
        for sex in ('female', 'male')
    }
    # Non-binary: female and male tables with equal mass.
    self._given['any'] = _merge(
        [(dict(self._given['female']), 0.5), (dict(self._given['male']), 0.5)]
    )
    self._family = _merge([(p.get('family_names', {}), s) for p, s in chosen])
    for key, table in (
        ('female given', self._given['female']),
        ('male given', self._given['male']),
        ('family', self._family),
    ):
      if not table:
        raise ValueError(
            f'{self._source}: {key} name pool is empty for pools {list(pools)}.'
        )
    self._real = {
        n.casefold() for n in snapshot.get('real_full_names', [])
    }

  def _choose(self, table: list[tuple[str, float]]) -> str:
    names, weights = zip(*table)
    return self._rng.choices(names, weights=weights, k=1)[0]

  def given_pool(self, gender: str | None) -> list[tuple[str, float]]:
    """The weighted given-name table for a gender (non-binary: both sexes)."""
    if gender in _FEMALE_GENDERS:
      return self._given['female']
    if gender in _MALE_GENDERS:
      return self._given['male']
    return self._given['any']

  def family_pool(self) -> list[tuple[str, float]]:
    return self._family

  def is_real_full_name(self, name: str) -> bool:
    return name.casefold() in self._real

  def sample_full_name(
      self,
      gender: str | None = None,
      used_names: Collection[str] = (),
      max_attempts: int = 1000,
  ) -> str:
    """Samples a name not in `used_names` and not a real person's name.

    Args:
      gender: 'man'/'male', 'woman'/'female'; anything else (e.g.
        'non-binary') samples from the union of both given-name pools.
      used_names: Names already taken.
      max_attempts: Draws before giving up.

    Returns:
      '<given> <family>'.

    Raises:
      ValueError: if no acceptable name is found in `max_attempts` draws.
    """
    given_table = self.given_pool(gender)
    rejected_real = 0
    for _ in range(max_attempts):
      name = f'{self._choose(given_table)} {self._choose(self._family)}'
      if name in used_names:
        continue
      if self.is_real_full_name(name):
        rejected_real += 1
        continue
      return name
    raise ValueError(
        f'{self._source}: no unused, non-real name after {max_attempts} draws'
        f' (gender={gender!r}, {len(used_names)} names used,'
        f' {rejected_real} draws matched real people).'
    )

  def sample_population(self, agents: Sequence[dict[str, Any]]) -> None:
    """Sets agent['name'] for every agent (uses agent['gender'])."""
    used: set[str] = set()
    for agent in agents:
      name = self.sample_full_name(agent.get('gender'), used)
      agent['name'] = name
      used.add(name)
