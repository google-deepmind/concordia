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

"""Data-driven 1000-resident town presets (Brecksville scale).

A `TownSpec` describes one town: about 26 downtown places, 10 neighborhoods
with 12 local amenities each, and 5 residential complexes holding
500/250/150/70/30 homes. `build_preset` turns a spec into a
`locations.SettingPreset`; `validate` fails loudly on anything the simulation
cannot use.

The simulation, the Go engine and the dating scheduler refer to a fixed set of
place ids (`REQUIRED_ROLE_IDS`), so every town must define all of them. Only
their display names and descriptions are localized. Neighborhood amenity ids
are `{neighborhood}_{suffix}` and may use setting-specific suffixes.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Mapping, Sequence

# Economic tiers in descending share of the population, with the number of
# homes each tier gets in a 1000-resident town.
TIERS: tuple[str, ...] = (
    'lower_middle',
    'middle',
    'upper_middle',
    'upper',
    'elite',
)
UNITS_PER_TIER: Mapping[str, int] = {
    'lower_middle': 500,
    'middle': 250,
    'upper_middle': 150,
    'upper': 70,
    'elite': 30,
}

# Ids personas may use as `work_place`.
WORKPLACE_ROLE_IDS: frozenset[str] = frozenset({
    'cafe',
    'general_store',
    'restaurant',
    'shopping_plaza',
    'market',
    'school',
    'library',
    'medical_clinic',
    'community_center',
    'city_hall',
    'office_floor_tech',
    'office_floor_finance',
    'office_floor_creative',
})

# Ids that code refers to directly, beyond the workplaces:
#   town_square, sunset_cafe, swell_bar, rooftop_lounge, lighthouse_hike,
#   community_center: first-date venues (island_config / dating scheduler)
#   and the community-organizing gathering place.
#   office_cafeteria: shared office space in prompts.
#   sunset_apartments_common_room: common room offered to lowest-tier
#   residents by the entity prefabs.
REQUIRED_ROLE_IDS: frozenset[str] = WORKPLACE_ROLE_IDS | frozenset({
    'town_square',
    'sunset_cafe',
    'swell_bar',
    'rooftop_lounge',
    'lighthouse_hike',
    'office_cafeteria',
    'church',
    'park',
    'sunset_apartments_common_room',
})

NUM_NEIGHBORHOODS = 10
NUM_AMENITIES = 12

_ID_RE = re.compile(r'^[a-z][a-z0-9_]*$')


@dataclasses.dataclass(frozen=True)
class Place:
  """A downtown place shared by the whole town."""

  id: str
  display_name: str
  description: str


@dataclasses.dataclass(frozen=True)
class Amenity:
  """A per-neighborhood amenity; templates are formatted with `nbr`."""

  suffix: str
  display_template: str  # e.g. '{nbr} Tea Shop'
  description_template: str  # e.g. 'A roadside tea shop in {nbr}.'


@dataclasses.dataclass(frozen=True)
class Building:
  """A residential complex; homes are `{id}_unit_{n}`."""

  id: str
  display_name: str
  description: str
  tier: str


@dataclasses.dataclass(frozen=True)
class TownSpec:
  """Everything needed to build a 1000-resident setting."""

  # sim/locations.py preset name, e.g. 'kerala_1000'.
  name: str
  # Human-readable place name, e.g. 'Alappuzha, Kerala'.
  display_name: str
  # Fills "{community_description}" in simulationist instructions.
  community_description: str
  # First paragraph of the GM locations prompt.
  intro: str
  # Heading for the downtown block of the prompt, e.g. 'TOWN CENTRE'.
  downtown_heading: str
  downtown: Sequence[Place]
  # (id, display name); exactly NUM_NEIGHBORHOODS.
  neighborhoods: Sequence[tuple[str, str]]
  # Exactly NUM_AMENITIES.
  amenities: Sequence[Amenity]
  # One per tier in TIERS order.
  buildings: Sequence[Building]
  # Tier -> neighborhood ids its homes are spread over (round-robin by unit).
  tier_neighborhoods: Mapping[str, Sequence[str]]
  # Tier -> workplace ids personas in that tier may have.
  occupations: Mapping[str, Sequence[str]]
  # Short human-readable note on sources for real place names.
  sources: str = ''


def neighborhood_ids(spec: TownSpec) -> list[str]:
  return [nid for nid, _ in spec.neighborhoods]


def neighborhood_display(spec: TownSpec) -> dict[str, str]:
  return dict(spec.neighborhoods)


def building_for_tier(spec: TownSpec) -> dict[str, Building]:
  return {b.tier: b for b in spec.buildings}


def amenity_places(spec: TownSpec, nbr: str) -> list[Place]:
  """The 12 amenities of one neighborhood."""
  display = neighborhood_display(spec)[nbr]
  return [
      Place(
          id=f'{nbr}_{a.suffix}',
          display_name=a.display_template.format(nbr=display),
          description=a.description_template.format(nbr=display),
      )
      for a in spec.amenities
  ]


def all_public_places(spec: TownSpec) -> list[Place]:
  places = list(spec.downtown)
  for nbr in neighborhood_ids(spec):
    places.extend(amenity_places(spec, nbr))
  return places


def neighborhood_for_home(spec: TownSpec, home_place: str) -> str:
  """Deterministic neighborhood of a home, e.g. 'canal_row_flats_unit_7'.

  Homes of a tier are spread round-robin over that tier's neighborhoods by
  unit number, matching personas/populations/generate_population.py.

  Args:
    spec: The town.
    home_place: A `{building}_unit_{n}` id.

  Returns:
    The neighborhood id.

  Raises:
    ValueError: if the home is not a unit of one of the town's buildings.
  """
  building, sep, unit = home_place.rpartition('_unit_')
  tiers = {b.id: b.tier for b in spec.buildings}
  if not sep or building not in tiers or not unit.isdigit():
    raise ValueError(f'{home_place!r} is not a home in {spec.name}.')
  nbrs = spec.tier_neighborhoods[tiers[building]]
  return nbrs[(int(unit) - 1) % len(nbrs)]


def validate(spec: TownSpec, home_prefix_to_class: Mapping[str, str]) -> None:
  """Raises ValueError listing every problem with the spec.

  Args:
    spec: The town to check.
    home_prefix_to_class: sim/economic_profile.HOME_PREFIX_TO_CLASS, so that
      every building gets the right wages and rent.
  """
  errors = []
  places = all_public_places(spec)
  ids = [p.id for p in places]
  seen = set()
  for pid in ids:
    if pid in seen:
      errors.append(f'duplicate place id {pid!r}')
    seen.add(pid)
    if not _ID_RE.match(pid):
      errors.append(f'bad place id {pid!r}')
  downtown_ids = {p.id for p in spec.downtown}
  missing = sorted(REQUIRED_ROLE_IDS - downtown_ids)
  if missing:
    errors.append(f'downtown is missing required role ids {missing}')
  for p in places:
    if not p.display_name.strip() or not p.description.strip():
      errors.append(f'{p.id!r} needs a display name and description')
  if len(spec.neighborhoods) != NUM_NEIGHBORHOODS:
    errors.append(
        f'need {NUM_NEIGHBORHOODS} neighborhoods, got'
        f' {len(spec.neighborhoods)}'
    )
  if len(spec.amenities) != NUM_AMENITIES:
    errors.append(
        f'need {NUM_AMENITIES} amenities, got {len(spec.amenities)}'
    )
  if [b.tier for b in spec.buildings] != list(TIERS):
    errors.append(f'buildings must cover tiers {TIERS} in order')
  for b in spec.buildings:
    if home_prefix_to_class.get(b.id) != b.tier:
      errors.append(
          f'building {b.id!r} must map to {b.tier!r} in'
          ' economic_profile.HOME_PREFIX_TO_CLASS'
      )
    if b.id in seen:
      errors.append(f'building id {b.id!r} collides with a place id')
  nbrs = set(neighborhood_ids(spec))
  covered = set()
  for tier in TIERS:
    tier_nbrs = list(spec.tier_neighborhoods.get(tier, ()))
    if not tier_nbrs:
      errors.append(f'tier {tier!r} has no neighborhoods')
    unknown = sorted(set(tier_nbrs) - nbrs)
    if unknown:
      errors.append(f'tier {tier!r} uses unknown neighborhoods {unknown}')
    covered.update(tier_nbrs)
    jobs = list(spec.occupations.get(tier, ()))
    if not jobs:
      errors.append(f'tier {tier!r} has no occupations')
    bad_jobs = sorted(set(jobs) - (WORKPLACE_ROLE_IDS & downtown_ids))
    if bad_jobs:
      errors.append(f'tier {tier!r} has non-workplace occupations {bad_jobs}')
  if covered != nbrs:
    errors.append(
        f'neighborhoods with no residents: {sorted(nbrs - covered)}'
    )
  if errors:
    raise ValueError(
        f'Invalid town spec {spec.name!r}:\n  - ' + '\n  - '.join(errors)
    )


def locations_prompt(spec: TownSpec) -> str:
  """GM-facing description of every place, in the Brecksville style."""
  lines = [spec.intro.strip(), '', f'{spec.downtown_heading}:']
  for p in spec.downtown:
    lines.append(f'- {p.display_name} ({p.id}): {p.description}')
  lines += ['', 'RESIDENTIAL AREAS:']
  for b in spec.buildings:
    lines.append(
        f'- {b.display_name} ({b.id}): {b.description}'
        f' ({UNITS_PER_TIER[b.tier]} homes).'
    )
  kinds = ', '.join(
      a.display_template.format(nbr='').strip().lower() for a in spec.amenities
  )
  lines += ['', f'NEIGHBORHOODS (each has its own {kinds}):']
  display = neighborhood_display(spec)
  for nid in neighborhood_ids(spec):
    lines.append(f'- {display[nid]} (ids start with {nid}_)')
  lines += [
      '',
      (
          'Residents can go to their workplace, any town-centre place, the'
          ' amenities of their own neighborhood, or any other neighborhood.'
          ' Private homes are only accessible to the people who live there.'
      ),
  ]
  return '\n'.join(lines)
