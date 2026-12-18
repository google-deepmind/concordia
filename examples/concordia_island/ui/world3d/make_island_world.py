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
r"""Generate the Concordia Island 3D atlas (+ SYNTHETIC residents) for world3d.

Writes into --out_dir:

  atlas_concordia_island_3d.json
      A 320x240-cell (6.4 km x 4.8 km) sculpted island for the 3D viewer. The
      geography follows the description in sim/towns/concordia_island.py:
      Harbour Town on the sheltered western harbour, a coral lagoon on the north
      coast, the surf-battered windward coast to the east, leeward hills inland
      and the lighthouse on the rocky southern point. Every place id, display
      name and neighbourhood comes from that TownSpec (`concordia_island_1000`),
      and each of the five residential complexes is one place whose id is
      the building id, so `<building>_unit_<n>` resolves to it (and the
      building's common space `<building>_common` maps to it) and a real
      Concordia Island run can be shown on this atlas without aliases.

  history_synthetic_concordia_island_3d.json   (unless --island_atlas_only)
      SYNTHETIC residents and movement for previewing the map. Every record is
      marked synthetic and the viewer shows a SYNTHETIC banner. It is not a
      simulation run.

Usage:
  python -m examples.concordia_island.ui.world3d.make_island_world \
      --out_dir=/tmp/world3d
  python -m examples.concordia_island.ui.world3d.serve_world3d \
      --data_dir=/tmp/world3d --atlas=concordia_island_3d
"""

import dataclasses
import datetime as dt
import heapq
import json
import math
import os
import random
from typing import Any

from absl import app
from absl import flags
from examples.concordia_island.sim import locations as locations_lib
from examples.concordia_island.sim import town_presets
from examples.concordia_island.sim.towns import concordia_island as town
import numpy as np
from scipy import ndimage

if 'out_dir' not in flags.FLAGS:
  flags.DEFINE_string('out_dir', '/tmp/world3d', 'Output directory.')
_SEED = flags.DEFINE_integer(
    'island_seed', 11, 'Random seed (output is deterministic).'
)
_AGENTS = flags.DEFINE_integer(
    'island_agents', 150, 'Number of SYNTHETIC residents.'
)
_DAYS = flags.DEFINE_integer(
    'island_days', 5, 'SYNTHETIC days to generate (8 ticks per day).'
)
_ATLAS_ONLY = flags.DEFINE_bool(
    'island_atlas_only', False, 'Write only the atlas (no synthetic history).'
)

ATLAS_ID = 'concordia_island_3d'
_SPEC = town.SPEC
_W, _H = 320, 240
_CELL_M = 20.0
_ELEV_EXAG = 1.7  # vertical exaggeration of the rendered relief
_TPD = 8
_DAY0 = dt.date(2026, 1, 1)  # a Thursday, like the simulation's start time

# Surface codes (terrain palette in index.html).
_S_GRASS, _S_SAND, _S_ROCK, _S_LAWN, _S_PAVED, _S_FIELD = 0, 1, 2, 3, 4, 5
_S_MARSH, _S_FOREST, _S_SCRUB, _S_QUAY, _S_PARK, _S_REEF = 6, 7, 8, 9, 10, 11
_S_SEAROCK = 12
# Vegetation codes; stored per cell as code * 4 + density (0..3).
_V_PALM, _V_BROAD, _V_HIGH, _V_SHRUB, _V_GROVE = 1, 2, 3, 4, 5

_X, _Y = np.meshgrid(np.arange(_W) + 0.5, np.arange(_H) + 0.5)

# Coast outline (x east, y south, as fractions of the map), clockwise from the
# harbour's north head. The harbour is the bay cut into the west coast.
_OUTLINE = (
    (0.105, 0.445),
    (0.118, 0.400),
    (0.132, 0.340),
    (0.160, 0.270),
    (0.215, 0.190),
    (0.285, 0.130),
    (0.355, 0.100),
    (0.425, 0.112),
    (0.485, 0.148),
    (0.555, 0.160),
    (0.620, 0.138),
    (0.680, 0.102),
    (0.750, 0.085),
    (0.810, 0.108),
    (0.855, 0.170),
    (0.885, 0.260),
    (0.900, 0.360),
    (0.893, 0.450),
    (0.905, 0.550),
    (0.885, 0.640),
    (0.850, 0.720),
    (0.790, 0.780),
    (0.720, 0.815),
    (0.655, 0.830),
    (0.618, 0.870),
    (0.602, 0.930),
    (0.577, 0.965),
    (0.548, 0.955),
    (0.527, 0.900),
    (0.500, 0.855),
    (0.440, 0.845),
    (0.375, 0.850),
    (0.310, 0.830),
    (0.250, 0.780),
    (0.200, 0.710),
    (0.160, 0.675),
    (0.128, 0.630),
    (0.105, 0.585),
    (0.150, 0.575),
    (0.200, 0.588),
    (0.238, 0.570),
    (0.255, 0.520),
    (0.250, 0.475),
    (0.225, 0.447),
    (0.180, 0.457),
    (0.140, 0.465),
)
_REEF = ((123, 17), (141, 11), (166, 8.5), (192, 9.5), (214, 13), (229, 18))
_REEF_PASSES = ((154, 9.5), (204, 11))
_LAGOON_SHORE = ((232, 28), (200, 42), (160, 47), (132, 38), (118, 28))
_CREEK = (
    (119, 211),
    (120, 198),
    (115, 191),
    (120, 185),
    (128, 182),
    (135, 177),
)

# Neighbourhood layout: centre x, y, radius x, y (cells), street-grid angle.
_NBR_LAYOUT: dict[str, tuple[float, float, float, float, float]] = {
    'harbourside': (86.0, 160.0, 13.0, 10.0, 0.0),
    'saltmarsh': (102.0, 180.0, 15.0, 9.0, 20.0),
    'lighthouse_point': (176.0, 206.0, 12.0, 8.0, -10.0),
    'banyan_heights': (146.0, 141.0, 14.0, 10.0, 30.0),
    'leeward_hills': (146.0, 108.0, 14.0, 10.0, -15.0),
    'palm_grove': (116.0, 66.0, 15.0, 10.0, 10.0),
    'coral_bay': (110.0, 38.0, 15.0, 8.0, 5.0),
    'lagoon_side': (170.0, 49.0, 17.0, 8.0, -5.0),
    'reef_point': (240.0, 33.0, 15.0, 8.0, 15.0),
    'windward': (268.0, 102.0, 11.0, 17.0, 0.0),
}
_NBR_LAYOUT = {
    k: (cx, cy, rx * 1.05, ry * 1.05, ang)
    for k, (cx, cy, rx, ry, ang) in _NBR_LAYOUT.items()
}
_NBR_COLOR = {
    'harbourside': '#f59e0b',
    'saltmarsh': '#84cc16',
    'lighthouse_point': '#ec4899',
    'banyan_heights': '#a855f7',
    'leeward_hills': '#8b5cf6',
    'palm_grove': '#22c55e',
    'coral_bay': '#fb7185',
    'lagoon_side': '#2dd4bf',
    'reef_point': '#38bdf8',
    'windward': '#f97316',
}
_DOWNTOWN = 'harbour_town'
# Downtown street grid: 6 x 10 blocks of 4 cells, mapped through cbd_warp.
# Blocks that hold a named downtown place are always part of the town.
_CBD_FIXED_BLOCKS = (
    (0, 3),
    (1, 3),
    (1, 2),
    (1, 4),
    (2, 3),
    (2, 4),
    (3, 6),
    (4, 1),
)
# 3D kinds whose model has fixed dimensions (scaled as a whole to fit a lot).
_ABS_KINDS = frozenset({
    'university',
    'plug_b96451c6_night_school',
    'hospital',
    'school',
    'town_square',
})

# Arterial roads: (id, name, mode, waypoints). Mode 3 = main coast road,
# 2 = collector, 1 = local, 0 = trail. Legs are routed over the terrain.
# ('cbd', key) is a street node on the edge of the downtown grid.
_ARTERIALS: tuple[tuple[str, str | None, int, tuple[Any, ...]], ...] = (
    (
        'coast_road',
        'Coast Road',
        3,
        (
            ('cbd', 'nw'),
            (72, 90),
            (62, 70),
            (76, 50),
            (110, 38),
            (140, 44),
            (170, 49),
            (206, 44),
            (240, 33),
            (262, 52),
            (268, 80),
            (268, 102),
            (270, 128),
            (262, 152),
            (250, 176),
            (226, 190),
            (203, 193),
            (178, 200),
            (150, 197),
            (102, 180),
            (90, 170),
            (86, 160),
            ('cbd', 'sw'),
        ),
    ),
    ('grove_road', None, 2, (('cbd', 'n'), (97, 89), (116, 66), (140, 44))),
    ('pass_road', None, 2, (('cbd', 'e1'), (146, 108), (205, 95), (268, 102))),
    (
        'heights_road',
        None,
        2,
        (('cbd', 'e2'), (146, 141), (150, 170), (150, 197)),
    ),
    ('point_road', None, 2, ((178, 200), (176, 206), (182, 223))),
    ('north_head_road', None, 2, (('cbd', 'nw'), (66, 101), (47, 100))),
    ('south_head_road', None, 2, (('cbd', 'sw'), (66, 147), (50, 146))),
    ('beach_lane', None, 1, ((62, 70), (55, 67))),
    (
        'lighthouse_trail',
        'Lighthouse Trail',
        0,
        ((150, 197), (163, 206), (171, 216), (177, 225), (182, 223)),
    ),
    ('summit_trail', None, 0, ((205, 95), (198, 108), (195, 119))),
)
_OFFICE_ROOF = 7.05  # roof deck of the office tower, cells above ground
_MAX_HOUSES = 420  # scenery houses per neighbourhood
_ROAD_W = {3: 0.62, 2: 0.50, 1: 0.32, 0: 0.15, 4: 0.34}
_ROAD_CLASS = {3: 'interstate', 2: 'arterial', 1: 'residential', 0: 'trail'}

# Downtown place id -> viewer category. Checked against the TownSpec.
_DOWNTOWN_CATEGORY = {
    'town_square': 'plaza',
    'cafe': 'cafe',
    'general_store': 'grocery',
    'restaurant': 'food',
    'shopping_plaza': 'retail',
    'market': 'retail',
    'school': 'education',
    'library': 'civic',
    'medical_clinic': 'health',
    'community_center': 'civic',
    'city_hall': 'civic',
    'office_cafeteria': 'food',
    'office_floor_tech': 'workplace',
    'office_floor_finance': 'workplace',
    'office_floor_creative': 'workplace',
    'church': 'worship',
    'park': 'park',
    'sunset_cafe': 'cafe',
    'swell_bar': 'bar',
    'rooftop_lounge': 'bar',
    'lighthouse_hike': 'nature',
    'lighthouse': 'landmark',
    'beach': 'waterfront',
    'fishing_dock': 'waterfront',
    'marina': 'waterfront',
    'ferry_terminal': 'transit',
    'sunset_apartments_common_room': 'home',
}
# Amenity suffix -> (category, 3D kind, width, depth, model scale, roof cells).
_AMENITY = {
    'fish_stall': ('food', 'stall', 0.75, 0.65, 1.0, 0.6),
    'plate_lunch': ('food', 'shack', 0.95, 0.85, 1.0, 0.7),
    'surf_shop': ('retail', 'shop', 0.95, 0.80, 1.0, 0.7),
    'chapel': ('worship', 'chapel', 1.15, 1.15, 1.0, 1.2),
    'bus_stop': ('transit', 'bus_stop', 0.70, 0.45, 1.0, 0.5),
    'dive_bar': ('bar', 'dive_bar', 1.05, 1.05, 1.0, 0.7),
    'laundromat': ('retail', 'shop', 0.95, 0.80, 1.0, 0.7),
    'corner_store': ('grocery', 'shop', 0.95, 0.80, 1.0, 0.7),
    'barber': ('retail', 'shop', 0.85, 0.75, 0.9, 0.7),
    'daycare': ('education', 'kids', 1.10, 1.10, 1.0, 0.6),
    'beach_access': ('park', 'beach_park', 1.30, 1.10, 1.0, 0.6),
    'community_hall': ('civic', 'hall', 1.20, 1.20, 1.0, 0.8),
}
# The five residential complexes of the TownSpec. Each is ONE place on the map
# (its id is the building id, so `<building>_unit_<n>` resolves to it):
# building id -> (neighbourhood, site offset in neighbourhood radii, number
# of buildings, building fields).
_COMPLEX: dict[str, tuple[str, tuple[float, float], int, dict[str, Any]]] = {
    'sunset_apartments': (
        'harbourside',
        (-0.3, -0.3),
        9,
        {
            'kind': 'zoned',
            'zone': 1,
            'tier': 3,
            'w': 1.25,
            'd': 1.0,
            'tint': 0xF2A65A,
        },
    ),
    'coral_village': (
        'coral_bay',
        (0.0, 0.0),
        10,
        {'kind': 'townhouses', 'w': 1.6, 'd': 0.9, 'tint': 0xF08A7B},
    ),
    'palm_heights': (
        'leeward_hills',
        (0.35, 0.0),
        4,
        {
            'kind': 'tower',
            'zone': 1,
            'tier': 4,
            'w': 1.5,
            'd': 1.5,
            'h': 2.2,
            'tint': 0xF5F0E6,
        },
    ),
    'ocean_view_estates': (
        'reef_point',
        (0.0, -0.45),
        10,
        {'kind': 'villa', 'w': 1.4, 'd': 1.25},
    ),
    'paradise_point': (
        'lighthouse_point',
        (0.2, 0.5),
        9,
        {'kind': 'mansion', 'w': 1.9, 'd': 1.6},
    ),
}
# Unnamed houses that line the neighbourhood streets (scenery), by the tiers
# that live in the neighbourhood: (kind, zone, tier, w, d).
_SCENERY = {
    'lower_middle': (('zoned', 1, 1, 0.72, 0.80),),
    'middle': (('zoned', 1, 2, 0.80, 0.85),),
    'upper_middle': (
        ('zoned', 1, 2, 0.80, 0.85),
        ('zoned', 1, 2, 0.80, 0.85),
        ('villa', 0, 1, 1.40, 1.25),
    ),
    'upper': (('villa', 0, 1, 1.40, 1.25),),
    'elite': (('villa', 0, 1, 1.40, 1.25),),
}


def _bilinear(f: np.ndarray, x: float, z: float) -> float:
  """Field value at a map position (cell units)."""
  fx = min(_W - 1.001, max(0.0, x - 0.5))
  fz = min(_H - 1.001, max(0.0, z - 0.5))
  i, j = int(fx), int(fz)
  tx, tz = fx - i, fz - j
  top = f[j, i] * (1 - tx) + f[j, i + 1] * tx
  bot = f[j + 1, i] * (1 - tx) + f[j + 1, i + 1] * tx
  return float(top * (1 - tz) + bot * tz)


def _smoothstep(a: Any, b: Any, x: Any) -> Any:
  t = np.clip((x - a) / (b - a), 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


def _blob(cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
  return np.exp(-(((_X - cx) / sx) ** 2 + ((_Y - cy) / sy) ** 2))


def _fbm(
    rs: np.random.RandomState, base: float, octaves: int, gain: float = 0.5
) -> np.ndarray:
  """Smooth value-noise fBm in about [-1, 1]; `base` lattice cells per width."""
  yy, xx = np.mgrid[0:_H, 0:_W]
  out = np.zeros((_H, _W))
  amp, norm, freq = 1.0, 0.0, base
  for _ in range(octaves):
    step = freq / _W
    lat = rs.uniform(-1.0, 1.0, size=(int(_H * step) + 4, int(freq) + 4))
    out += amp * ndimage.map_coordinates(
        lat,
        np.array([yy * step + 1.0, xx * step + 1.0]),
        order=3,
        mode='nearest',
    )
    norm += amp
    amp *= gain
    freq *= 2.0
  return out / norm


def _chaikin(
    pts: list[tuple[float, float]], iters: int, closed: bool
) -> list[tuple[float, float]]:
  """Corner-cutting smoothing; open polylines keep their end points."""
  for _ in range(iters):
    out: list[tuple[float, float]] = []
    n = len(pts)
    rng = range(n) if closed else range(n - 1)
    if not closed:
      out.append(pts[0])
    for i in rng:
      (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
      out.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
      out.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
    if not closed:
      out.append(pts[-1])
    pts = out
  return pts


def _raster_polygon(poly: Any) -> np.ndarray:
  """Even-odd scanline fill of a polygon given in cell coordinates."""
  mask = np.zeros((_H, _W), bool)
  px = np.array([p[0] for p in poly])
  py = np.array([p[1] for p in poly])
  qx, qy = np.roll(px, -1), np.roll(py, -1)
  for j in range(_H):
    yc = j + 0.5
    cross = ((py <= yc) & (qy > yc)) | ((qy <= yc) & (py > yc))
    if not cross.any():
      continue
    xs = np.sort(
        px[cross]
        + (yc - py[cross]) * (qx[cross] - px[cross]) / (qy[cross] - py[cross])
    )
    for a, b in zip(xs[0::2], xs[1::2]):
      i0 = max(0, int(math.ceil(a - 0.5)))
      i1 = min(_W, int(math.floor(b - 0.5)) + 1)
      if i1 > i0:
        mask[j, i0:i1] = True
  return mask


def _polyline_mask(pts: Any, step: float = 0.25) -> np.ndarray:
  """Cells touched by a polyline (cell coordinates)."""
  mask = np.zeros((_H, _W), bool)
  for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
    n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
    for k in range(n + 1):
      x, y = x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n
      if 0 <= int(x) < _W and 0 <= int(y) < _H:
        mask[int(y), int(x)] = True
  return mask


def _resample(
    pts: list[tuple[float, float]], step: float
) -> list[tuple[float, float]]:
  """Points every ~`step` along a polyline, keeping both end points."""
  out = [pts[0]]
  carry = 0.0
  for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
    seg = math.hypot(x1 - x0, y1 - y0)
    if seg < 1e-9:
      continue
    d = step - carry
    while d < seg:
      out.append((x0 + (x1 - x0) * d / seg, y0 + (y1 - y0) * d / seg))
      d += step
    carry = seg - (d - step)
  if math.hypot(out[-1][0] - pts[-1][0], out[-1][1] - pts[-1][1]) < step * 0.4:
    out[-1] = pts[-1]
  else:
    out.append(pts[-1])
  return out


def _simplify(
    pts: list[tuple[float, float]], eps: float
) -> list[tuple[float, float]]:
  """Douglas-Peucker simplification."""
  if len(pts) < 3:
    return pts
  (x0, y0), (x1, y1) = pts[0], pts[-1]
  dx, dy = x1 - x0, y1 - y0
  ln = math.hypot(dx, dy) or 1e-9
  best, bi = -1.0, 0
  for i in range(1, len(pts) - 1):
    d = abs((pts[i][0] - x0) * dy - (pts[i][1] - y0) * dx) / ln
    if d > best:
      best, bi = d, i
  if best <= eps:
    return [pts[0], pts[-1]]
  return _simplify(pts[: bi + 1], eps)[:-1] + _simplify(pts[bi:], eps)


@dataclasses.dataclass
class _Terrain:
  """Fields of the sculpted island, all (H, W) arrays."""

  land: np.ndarray
  elev: np.ndarray  # metres; sea floor is negative
  d_in: np.ndarray  # cells from the coast, on land
  d_out: np.ndarray  # cells from the coast, at sea
  beach: np.ndarray
  cliff: np.ndarray
  marsh: np.ndarray
  lagoon: np.ndarray
  reef: np.ndarray
  creek: np.ndarray
  n_mid: np.ndarray
  n_fine: np.ndarray


def _nbr_weight(nbr: str, scale: float = 1.0) -> np.ndarray:
  cx, cy, rx, ry, _ = _NBR_LAYOUT[nbr]
  r = np.sqrt(((_X - cx) / (rx * scale)) ** 2 + ((_Y - cy) / (ry * scale)) ** 2)
  return 1.0 - _smoothstep(0.8, 1.25, r)


def _cbd_weight() -> np.ndarray:
  wx = _smoothstep(80.0, 84.0, _X) * (1.0 - _smoothstep(113.0, 118.0, _X))
  wy = _smoothstep(96.0, 101.0, _Y) * (1.0 - _smoothstep(151.0, 156.0, _Y))
  return wx * wy


def _build_terrain(seed: int) -> _Terrain:
  """Coastline, relief, bathymetry, lagoon, reef and tidal creek."""
  rs = np.random.RandomState(seed)
  n_coast = _fbm(rs, 14.0, 3)
  n_big = _fbm(rs, 5.0, 4)
  n_mid = _fbm(rs, 16.0, 4)
  n_fine = _fbm(rs, 48.0, 3)

  outline = _chaikin([(x * _W, y * _H) for x, y in _OUTLINE], 3, closed=True)
  land = _raster_polygon(outline)
  sd = ndimage.distance_transform_edt(land) - ndimage.distance_transform_edt(
      ~land
  )
  land = (sd + 2.2 * n_coast) > 0.0
  # Engineered harbour front: a straight quay on the bay's east shore.
  land[108:141, 82:92] = True
  land[112:137, 64:82] = False
  lab, n = ndimage.label(land)
  sizes = ndimage.sum(land, lab, range(1, n + 1))
  land = lab == (1 + int(np.argmax(sizes)))
  sea_lab, _ = ndimage.label(~land)
  land = sea_lab != sea_lab[0, 0]  # fill lakes
  creek = (
      ndimage.distance_transform_edt(~_polyline_mask(_CREEK)) < 0.95
  ) & land
  land &= ~creek

  d_in = ndimage.distance_transform_edt(land)
  d_out = ndimage.distance_transform_edt(~land)

  beach = np.max(
      [
          _blob(53, 66, 26, 26),
          _blob(115, 24, 22, 10),
          _blob(170, 37, 34, 10),
          _blob(243, 21, 20, 9),
          0.55 * _blob(109, 204, 26, 8),
          _blob(286, 106, 8, 8),
          _blob(160, 205, 8, 6),
      ],
      axis=0,
  )
  cliff = np.max(
      [
          _blob(290, 132, 14, 30),
          _blob(275, 168, 22, 22),
          0.9 * _blob(243, 192, 24, 12),
          0.7 * _blob(211, 199, 18, 9),
          _blob(186, 224, 20, 18),
          0.6 * _blob(285, 72, 14, 20),
          0.5 * _blob(38, 100, 10, 12),
      ],
      axis=0,
  ) * (1.0 - np.clip(beach, 0, 1))
  marsh = _blob(112, 194, 20, 9)

  hills = (
      300.0 * _blob(195, 120, 36, 28)
      + 210.0 * _blob(224, 158, 22, 22)
      + 110.0 * _blob(192, 182, 16, 20)
      + 110.0 * _blob(160, 125, 20, 16)
      + 90.0 * _blob(202, 74, 22, 14)
      + 42.0 * _blob(180, 216, 12, 14)
  )
  ridged = (1.0 - np.abs(n_mid)) ** 2
  hills = hills * (0.50 + 0.95 * ridged**1.5) + 30.0 * n_fine * _smoothstep(
      25.0, 140.0, hills
  )
  gate = _smoothstep(0.4, 3.0 + 13.0 * (1.0 - cliff), d_in)
  coastal = (
      1.3
      + 8.0 * (1.0 - np.exp(-d_in / 8.0))
      + 2.5 * n_mid * _smoothstep(2.0, 8.0, d_in)
  )
  cliff_h = (
      cliff * (38.0 + 34.0 * (0.5 + 0.5 * n_big)) * _smoothstep(0.3, 1.8, d_in)
  )
  e = coastal + hills * gate + cliff_h
  bz = np.clip(beach, 0, 1) * _smoothstep(5.0, 1.0, d_in)
  e = e * (1.0 - bz) + (0.7 + 0.42 * d_in) * bz
  mz = 0.85 * marsh * (1.0 - _smoothstep(6.0, 40.0, e))
  e = e * (1.0 - mz) + (1.1 + 0.6 * (0.5 + 0.5 * n_fine)) * mz

  # Building sites: ease the relief under the town and the neighbourhoods.
  smooth = ndimage.gaussian_filter(e, 2.5)
  for nbr in _NBR_LAYOUT:
    w = 0.75 * _nbr_weight(nbr)
    e = e * (1.0 - w) + smooth * w
  cw = _cbd_weight()
  e = e * (1.0 - cw) + np.clip(smooth, 2.6, 8.0) * cw
  e[108:141, 82:85] = 2.2  # quay
  e = np.maximum(e, 0.5)

  depth = (
      0.9
      + d_out * (0.5 + 0.8 * (1.0 - np.clip(beach, 0, 1)))
      + 0.018 * d_out**2
  )
  harbour = (_X < 84) & (_X > 28) & (_Y > 102) & (_Y < 146)
  depth = np.where(harbour, np.maximum(depth, 2.2 + 1.5 * d_out), depth)
  lagoon = _raster_polygon(list(_REEF) + list(_LAGOON_SHORE)) & ~land
  depth = np.where(
      lagoon, 1.3 + 2.4 * _smoothstep(0.0, 7.0, d_out) + 0.5 * n_fine, depth
  )
  reef_d = ndimage.distance_transform_edt(~_polyline_mask(_REEF))
  reef = (reef_d < 1.7) & ~land
  for px, py in _REEF_PASSES:
    reef &= np.hypot(_X - px, _Y - py) > 3.2
  depth = np.where(reef, 0.45 + 0.3 * reef_d, depth)
  depth = np.where(creek, 1.2, depth)
  depth = np.clip(depth, 0.35, 46.0)
  elev = np.where(land, e, -depth)
  return _Terrain(
      land,
      elev,
      d_in,
      d_out,
      beach,
      cliff,
      marsh,
      lagoon,
      reef,
      creek,
      n_mid,
      n_fine,
  )


def _astar(
    base: list[float],
    elev: list[float],
    passable: list[bool],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
  """Least-cost 8-connected path that avoids steep grades."""
  sx, sz = start
  gx, gz = goal
  best = {sz * _W + sx: 0.0}
  prev: dict[int, int] = {}
  heap = [(0.0, sx, sz)]
  steps = (
      (1, 0, 1.0),
      (-1, 0, 1.0),
      (0, 1, 1.0),
      (0, -1, 1.0),
      (1, 1, 1.4142),
      (1, -1, 1.4142),
      (-1, 1, 1.4142),
      (-1, -1, 1.4142),
  )
  done = False
  while heap:
    f, x, z = heapq.heappop(heap)
    idx = z * _W + x
    if x == gx and z == gz:
      done = True
      break
    g = best[idx]
    if f - 0.45 * math.hypot(gx - x, gz - z) > g + 1e-9:
      continue
    e0 = elev[idx]
    for dx, dz, dl in steps:
      nx, nz = x + dx, z + dz
      if not (0 <= nx < _W and 0 <= nz < _H):
        continue
      ni = nz * _W + nx
      if not passable[ni]:
        continue
      grade = abs(elev[ni] - e0) / (dl * _CELL_M)
      c = dl * (
          base[ni]
          + 240.0 * grade * grade
          + (40.0 * (grade - 0.14) if grade > 0.14 else 0.0)
      )
      ng = g + c
      if ng < best.get(ni, float('inf')):
        best[ni] = ng
        prev[ni] = idx
        heapq.heappush(heap, (ng + 0.45 * math.hypot(gx - nx, gz - nz), nx, nz))
  if not done:
    raise ValueError(f'No land route from {start} to {goal}.')
  path = []
  idx = gz * _W + gx
  while True:
    path.append((idx % _W, idx // _W))
    if idx == sz * _W + sx:
      break
    idx = prev[idx]
  return path[::-1]


@dataclasses.dataclass
class _Road:
  rid: str
  name: str | None
  mode: int  # 3 main, 2 collector, 1 local, 0 trail, 4 pier / boardwalk
  pts: list[tuple[float, float]]
  town: bool = False  # town street: kerbs and street lamps


class _Occupancy:
  """What is already built on, at a quarter-cell resolution."""

  RES = 8

  def __init__(self):
    self.grid = np.zeros((_H * self.RES, _W * self.RES), bool)

  def _points(self, cx, cz, w, d, rot, margin):
    us = np.arange(-w / 2 - margin, w / 2 + margin + 1e-6, 0.1)
    vs = np.arange(-d / 2 - margin, d / 2 + margin + 1e-6, 0.1)
    uu, vv = np.meshgrid(us, vs)
    c, s = math.cos(rot), math.sin(rot)
    xs = np.floor((cx + uu * c + vv * s) * self.RES).astype(int).ravel()
    zs = np.floor((cz - uu * s + vv * c) * self.RES).astype(int).ravel()
    return xs, zs

  def rect_free(self, cx, cz, w, d, rot, margin=0.04) -> bool:
    xs, zs = self._points(cx, cz, w, d, rot, margin)
    if xs.min() < 0 or zs.min() < 0 or xs.max() >= self.grid.shape[1]:
      return False
    if zs.max() >= self.grid.shape[0]:
      return False
    return not self.grid[zs, xs].any()

  def mark_rect(self, cx, cz, w, d, rot, margin=0.06) -> None:
    xs, zs = self._points(cx, cz, w, d, rot, margin)
    ok = (
        (xs >= 0)
        & (zs >= 0)
        & (xs < self.grid.shape[1])
        & (zs < self.grid.shape[0])
    )
    self.grid[zs[ok], xs[ok]] = True

  def mark_path(self, pts, width) -> None:
    r = width / 2
    for x, z in _resample(list(pts), 0.2):
      self.mark_rect(x, z, 2 * r, 2 * r, 0.0, 0.0)

  def cell_fraction(self) -> np.ndarray:
    g = self.grid.reshape((_H, self.RES, _W, self.RES))
    return g.mean(axis=(1, 3))


class _IslandBuilder:
  """Roads, lots, buildings and places on top of the terrain."""

  def __init__(self, terrain: _Terrain, rng: random.Random):
    self.t = terrain
    self.rng = rng
    self.occ = _Occupancy()
    self.roads: list[_Road] = []
    self.buildings: list[dict[str, Any]] = []
    self.places: list[dict[str, Any]] = []
    self.vehicles: list[dict[str, Any]] = []
    self.road_mode = np.zeros((_H, _W), np.int32)
    self.deck = np.zeros((_H, _W), bool)
    self.cand: list[tuple[float, float, float, float, float]] = []
    self._cand_arr: np.ndarray | None = None
    zero = np.zeros((_H, _W))
    self.wlow = (zero, zero)  # low-frequency street warp (downtown)
    self.whigh = (zero, zero)  # higher-frequency street warp (neighbourhoods)
    self.cbd_blocks: set[tuple[int, int]] = set()
    self.cbd_attach: dict[str, tuple[float, float]] = {}
    gy, gx = np.gradient(terrain.elev)
    self.slope = np.hypot(gx, gy)  # metres per cell

  # ---------------------------------------------------------------- helpers
  def cell(self, x: float, z: float) -> tuple[int, int]:
    return min(_W - 1, max(0, int(x))), min(_H - 1, max(0, int(z)))

  def is_land(self, x: float, z: float) -> bool:
    i, j = self.cell(x, z)
    return bool(self.t.land[j, i])

  def snap_land(
      self, x: float, z: float, min_in: float = 1.5
  ) -> tuple[int, int]:
    """Nearest cell that is at least `min_in` cells inland."""
    ok = self.t.d_in >= min_in
    d = np.where(ok, np.hypot(_X - x, _Y - z), np.inf)
    j, i = divmod(int(np.argmin(d)), _W)
    return i, j

  def shore_from(
      self, x: float, z: float, dx: float, dz: float
  ) -> tuple[float, float]:
    """Marches from a land point in a direction; returns the last land point."""
    ln = math.hypot(dx, dz)
    dx, dz = dx / ln, dz / ln
    if not self.is_land(x, z):
      raise ValueError(f'shore_from start ({x}, {z}) is not on land.')
    for _ in range(400):
      if not self.is_land(x + dx * 0.25, z + dz * 0.25):
        return x, z
      x, z = x + dx * 0.25, z + dz * 0.25
    raise ValueError('shore_from: no water found.')

  # ------------------------------------------------------------------ roads
  def add_road(self, road: _Road, check_land: bool = True) -> None:
    """Registers a road: occupancy, per-cell road mode and deck cells."""
    if check_land and road.mode != 4:
      for x, z in road.pts:
        i, j = self.cell(x, z)
        if not (self.t.land[j, i] or self.t.creek[j, i]):
          raise ValueError(
              f'Road {road.rid} leaves the land at ({x:.1f}, {z:.1f}).'
          )
    self.roads.append(road)
    self.occ.mark_path(road.pts, _ROAD_W[road.mode])
    for x, z in _resample(list(road.pts), 0.3):
      i, j = self.cell(x, z)
      self.road_mode[j, i] = max(self.road_mode[j, i], max(1, road.mode))
      if not self.t.land[j, i]:
        self.deck[j, i] = True

  def route_arterials(self) -> None:
    """Routes every arterial leg over the terrain with A*."""
    t = self.t
    passable = (t.land & (t.d_in >= 0.5)) | t.creek
    base0 = 1.0 + 3.0 * (t.d_in < 1.6) + 8.0 * t.creek
    elev_l = t.elev.ravel().tolist()
    pass_l = passable.ravel().tolist()
    near_road = np.zeros((_H, _W), bool)
    for rid, name, mode, wps in _ARTERIALS:
      nodes = [
          self.cbd_attach[w[1]] if w[0] == 'cbd' else (float(w[0]), float(w[1]))
          for w in wps
      ]
      for k in range(len(nodes) - 1):
        a, b = nodes[k], nodes[k + 1]
        sa, sb = self.snap_land(*a, min_in=0.9), self.snap_land(*b, min_in=0.9)
        for (px, pz), (qx, qz) in ((a, sa), (b, sb)):
          if math.hypot(px - qx - 0.5, pz - qz - 0.5) > 3.0:
            raise ValueError(f'{rid}: waypoint ({px}, {pz}) is not on land.')
        ends = (np.hypot(_X - a[0], _Y - a[1]) < 4.5) | (
            np.hypot(_X - b[0], _Y - b[1]) < 4.5
        )
        base = base0 + 2.5 * (near_road & ~ends)
        cells = _astar(base.ravel().tolist(), elev_l, pass_l, sa, sb)
        pts = [(i + 0.5, j + 0.5) for i, j in cells]
        pts[0], pts[-1] = a, b
        if len(pts) > 2:
          pts = _simplify(pts, 0.9)
          pts = _chaikin(pts, 3, closed=False)
        pts = _resample(pts, 0.7)
        self.add_road(_Road(f'{rid}_{k}', name, mode, pts), check_land=False)
        if mode >= 2:
          near_road |= ndimage.binary_dilation(
              _polyline_mask(pts), iterations=2
          )

  def init_warp(self, rs: np.random.RandomState) -> None:
    """Smooth displacement fields that bend the street grids."""
    self.wlow = (_fbm(rs, 9.0, 1), _fbm(rs, 9.0, 1))
    self.whigh = (_fbm(rs, 16.0, 2), _fbm(rs, 16.0, 2))

  def cbd_warp(self, gx: float, gz: float) -> tuple[float, float]:
    """Downtown grid position -> map position.

    The grid is square along the quay; going inland its streets fan out, the
    avenues bow, and everything bends with low-frequency noise.

    Args:
      gx: Grid x (85 at the quay avenue, 4 cells per block).
      gz: Grid z (106 at the northernmost street).

    Returns:
      The map position (cells).
    """
    u = min(1.3, max(0.0, (gx - 85.0) / 24.0))
    ramp = float(_smoothstep(0.0, 0.6, u))
    x = (
        gx
        + ramp * 2.0 * _bilinear(self.wlow[0], gx, gz)
        + ramp * 0.5 * math.sin((gx - 85.0) * 0.42 + 1.0)  # uneven blocks
        + 2.0 * u * u * math.sin((gz - 126.0) / 11.0)  # avenues bow
    )
    z = (
        gz
        + ramp * 2.0 * _bilinear(self.wlow[1], gx, gz)
        + ramp * 0.5 * math.sin((gz - 106.0) * 0.33 + 0.5)  # uneven blocks
        + 0.24 * u * (gz - 126.0)  # streets fan out
    )
    return x, z

  def cbd_streets(self) -> None:
    """Harbour Town's streets: a bent grid with a ragged inland edge."""
    rng = self.rng
    blocks = set(_CBD_FIXED_BLOCKS)
    for bi in range(6):
      for bj in range(10):
        f = ((bi + 0.5) / (6.1 + rng.uniform(-0.9, 0.9))) ** 2 + (
            (bj - 4.3 + rng.uniform(-0.6, 0.6)) / 5.0
        ) ** 2
        if (bi == 0 and 1 <= bj <= 8) or f <= 1.0:
          blocks.add((bi, bj))
    self.cbd_blocks = blocks
    nodes: set[tuple[int, int]] = set()

    def flush(run: list[tuple[int, int]], rid: str, mode: int) -> None:
      if len(run) < 2:
        return
      nodes.update(run)
      pts = [self.cbd_warp(85.0 + 4.0 * c, 106.0 + 4.0 * r) for c, r in run]
      self.add_road(_Road(rid, None, mode, pts, True))

    for r in range(11):  # streets: row line r, running inland
      run: list[tuple[int, int]] = []
      k = 0
      for c in range(7):
        if c < 6 and ((c, r - 1) in blocks or (c, r) in blocks):
          run = run or [(c, r)]
          run.append((c + 1, r))
          continue
        flush(run, f'cbd_st{r}_{k}', 2 if r == 4 else 1)
        k += len(run) >= 2
        run = []
    for c in range(7):  # avenues: column line c, running along the harbour
      run = []
      k = 0
      for r in range(11):
        if r < 10 and ((c - 1, r) in blocks or (c, r) in blocks):
          run = run or [(c, r)]
          run.append((c, r + 1))
          continue
        flush(run, f'cbd_av{c}_{k}', 2 if c in (0, 3) else 1)
        k += len(run) >= 2
        run = []

    def at(node: tuple[int, int]) -> tuple[float, float]:
      return self.cbd_warp(85.0 + 4.0 * node[0], 106.0 + 4.0 * node[1])

    def col(c: int) -> list[tuple[int, int]]:
      return [n for n in nodes if n[0] == c]

    def row(r: int) -> list[tuple[int, int]]:
      return [n for n in nodes if n[1] == r]

    for key, cands in (('n', col(3)), ('e1', row(3)), ('e2', row(8))):
      if not cands:
        raise ValueError(f'Downtown has no street node for arterial {key!r}.')
    self.cbd_attach = {
        'nw': at(min(col(0), key=lambda n: n[1])),
        'sw': at(max(col(0), key=lambda n: n[1])),
        'n': at(min(col(3), key=lambda n: n[1])),
        'e1': at(max(row(3), key=lambda n: n[0])),
        'e2': at(max(row(8), key=lambda n: n[0])),
    }

  def buildable(
      self, x: float, z: float, max_slope: float = 7.5, min_in: float = 1.1
  ) -> bool:
    if not (1 <= x < _W - 1 and 1 <= z < _H - 1):
      return False
    i, j = self.cell(x, z)
    return bool(
        self.t.land[j, i]
        and self.t.d_in[j, i] >= min_in
        and self.slope[j, i] <= max_slope
    )

  def local_streets(self, nbr: str) -> None:
    """An irregular street net: uneven blocks, bent streets, a ragged edge."""
    cx, cy, rx, ry, ang = _NBR_LAYOUT[nbr]
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    rng = self.rng
    art = ndimage.binary_dilation(self.road_mode >= 2, iterations=1)

    def lines(extent: float, lo: float, hi: float) -> list[float]:
      """Street offsets with uneven spacing; always includes 0 (the spine)."""
      pos = [0.0]
      while pos[-1] < extent:
        pos.append(pos[-1] + rng.uniform(lo, hi))
      neg = [0.0]
      while neg[-1] > -extent:
        neg.append(neg[-1] - rng.uniform(lo, hi))
      return sorted(set(pos + neg))

    us, vs = lines(rx * 1.5, 2.5, 3.8), lines(ry * 1.5, 2.3, 3.4)
    ph = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(3)]
    w0 = (_bilinear(self.whigh[0], cx, cy), _bilinear(self.whigh[1], cx, cy))

    def node(u: float, v: float) -> tuple[float, float] | None:
      th = math.atan2(v / ry, u / rx)
      edge = (
          1.0
          + 0.22 * math.sin(2 * th + ph[0])
          + 0.16 * math.sin(3 * th + ph[1])
          + 0.10 * math.sin(5 * th + ph[2])
      )
      if math.hypot(u / rx, v / ry) > edge:
        return None
      x0, z0 = cx + u * c + v * s, cy - u * s + v * c
      if not (2 <= x0 < _W - 2 and 2 <= z0 < _H - 2):
        return None
      x = x0 + 2.4 * (_bilinear(self.whigh[0], x0, z0) - w0[0])
      z = z0 + 2.4 * (_bilinear(self.whigh[1], x0, z0) - w0[1])
      return (x, z) if self.buildable(x, z, 9.0, 1.3) else None

    def edge_ok(a, b) -> bool:
      hits = 0
      for k in range(1, 6):
        x, z = a[0] + (b[0] - a[0]) * k / 6, a[1] + (b[1] - a[1]) * k / 6
        if not self.buildable(x, z, 9.5, 1.2):
          return False
        i, j = self.cell(x, z)
        hits += bool(art[j, i])
      return hits < 3

    def runs(
        line: list[tuple[float, float] | None], tag: str, spine: bool
    ) -> None:
      """Streets along one grid line; some links are left out (dead ends)."""
      cur: list[tuple[float, float]] = []
      k = 0
      for p in line + [None]:
        if p is not None and (
            not cur or (edge_ok(cur[-1], p) and (spine or rng.random() > 0.1))
        ):
          cur.append(p)
          continue
        if len(cur) >= 2:
          self.add_road(_Road(f'{nbr}_{tag}_{k}', None, 1, cur, True), False)
          k += 1
        cur = [p] if p is not None else []

    for j, v in enumerate(vs):
      runs([node(u, v) for u in us], f'r{j}', v == 0.0)
    for i, u in enumerate(us):
      runs([node(u, v) for v in vs], f'c{i}', u == 0.0)

  def collect_candidates(self) -> None:
    """Road-frontage positions on both sides of every drivable road."""
    for road in self.roads:
      if road.mode in (0, 4):
        continue
      hw = _ROAD_W[road.mode] / 2
      pts = _resample(list(road.pts), 0.45)
      for k in range(1, len(pts) - 1):
        tx, tz = pts[k + 1][0] - pts[k - 1][0], pts[k + 1][1] - pts[k - 1][1]
        ln = math.hypot(tx, tz) or 1.0
        nx, nz = -tz / ln, tx / ln
        for side in (1.0, -1.0):
          self.cand.append((pts[k][0], pts[k][1], nx * side, nz * side, hw))
    self.rng.shuffle(self.cand)
    self._cand_arr = np.array(self.cand)

  # -------------------------------------------------------------- buildings
  def add_building(
      self,
      kind: str,
      cx: float,
      cz: float,
      w: float,
      d: float,
      rot: float = 0.0,
      zone: int = 0,
      tier: int = 1,
      scale: float = 1.0,
      mark: bool = True,
      **extra: Any,
  ) -> dict[str, Any]:
    """Adds a building record (centre, footprint, facing) and marks its lot."""
    bid = len(self.buildings) + 1
    b = {
        'id': bid,
        'x': int(math.floor(cx - w / 2)),
        'z': int(math.floor(cz - d / 2)),
        'w': round(w, 2),
        'd': round(d, 2),
        'cx': round(cx, 2),
        'cz': round(cz, 2),
        'rot': round(rot, 3),
        'kind': kind,
        'zone': zone,
        'tier': tier,
        'archSeed': self.rng.randrange(1, 2**31),
        'renovationLevel': 0,
    }
    if abs(scale - 1.0) > 1e-6:
      b['s'] = round(scale, 3)
    b.update(extra)
    self.buildings.append(b)
    if mark:
      self.occ.mark_rect(cx, cz, w, d, rot)
    return b

  def place_on_road(
      self,
      target: tuple[float, float],
      kind: str,
      w: float,
      d: float,
      max_dist: float,
      region: Any = None,
      max_slope: float = 7.5,
      **kw: Any,
  ) -> tuple[dict[str, Any], tuple[float, float]] | None:
    """Puts a building on the free road-front lot nearest to `target`.

    Args:
      target: Where the building is wanted (cells).
      kind: 3D building kind.
      w: Lot width along the road (cells).
      d: Lot depth (cells).
      max_dist: Search radius around `target` (cells).
      region: Optional predicate (x, z) -> bool the lot centre must satisfy.
      max_slope: Steepest buildable ground (metres per cell).
      **kw: Extra building fields (zone, tier, scale, ...).

    Returns:
      The building and its street-side anchor, or None if there is no free lot
      within `max_dist` cells.
    """
    arr = self._cand_arr
    assert arr is not None
    dist = np.hypot(arr[:, 0] - target[0], arr[:, 1] - target[1])
    for k in np.argsort(dist, kind='stable'):
      if dist[k] > max_dist:
        break
      px, pz, nx, nz, hw = arr[k]
      off = hw + 0.22 + d / 2
      cx, cz = px + nx * off, pz + nz * off
      if region is not None and not region(cx, cz):
        continue
      rot = math.atan2(-nx, -nz)
      c, s = math.cos(rot), math.sin(rot)
      corners = [(cx, cz)]
      for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corners.append((
            cx + u * w / 2 * c + v * d / 2 * s,
            cz - u * w / 2 * s + v * d / 2 * c,
        ))
      if not all(self.buildable(x, z, max_slope, 0.9) for x, z in corners):
        continue
      if not self.occ.rect_free(cx, cz, w, d, rot):
        continue
      b = self.add_building(kind, cx, cz, w, d, rot, **kw)
      anchor = (cx - nx * (d / 2 + 0.1), cz - nz * (d / 2 + 0.1))
      return b, anchor
    return None

  def try_lot(
      self,
      k: int,
      kind: str,
      w: float,
      d: float,
      max_slope: float = 7.5,
      **kw: Any,
  ) -> tuple[dict[str, Any], tuple[float, float]] | None:
    """Builds on road-frontage candidate `k` if that lot is free and level."""
    assert self._cand_arr is not None
    px, pz, nx, nz, hw = self._cand_arr[k]
    off = hw + 0.22 + d / 2
    cx, cz = px + nx * off, pz + nz * off
    rot = math.atan2(-nx, -nz)
    c, s = math.cos(rot), math.sin(rot)
    corners = [(cx, cz)]
    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
      corners.append((
          cx + u * w / 2 * c + v * d / 2 * s,
          cz - u * w / 2 * s + v * d / 2 * c,
      ))
    if not all(self.buildable(x, z, max_slope, 0.9) for x, z in corners):
      return None
    if not self.occ.rect_free(cx, cz, w, d, rot):
      return None
    b = self.add_building(kind, cx, cz, w, d, rot, **kw)
    return b, (cx - nx * (d / 2 + 0.1), cz - nz * (d / 2 + 0.1))

  def add_place(
      self,
      pid: str,
      name: str,
      category: str,
      district: str,
      anchor: tuple[float, float],
      b: dict[str, Any],
      roof_cells: float,
      major: bool = False,
      **extra: Any,
  ) -> None:
    """Adds an atlas place anchored at `anchor`, drawn by building `b`."""
    place = {
        'id': pid,
        'name': name,
        'category': category,
        'district': district,
        'xy': [round(anchor[0], 2), round(anchor[1], 2)],
        'bldg_xy': [b['cx'], b['cz']],
        'citysim_bldg': b['id'],
        'rot': b['rot'],
        'roof_cells': roof_cells,
        'major': major,
    }
    place.update(extra)
    self.places.append(place)

  def add_pier(
      self, rid: str, a: tuple[float, float], b: tuple[float, float]
  ) -> None:
    self.add_road(_Road(rid, None, 4, _resample([a, b], 0.5)), check_land=False)


def _front(
    rot: float, d: float, cx: float, cz: float, gap: float = 0.1
) -> tuple[float, float]:
  """Point just in front (local +z) of a building."""
  return cx + math.sin(rot) * (d / 2 + gap), cz + math.cos(rot) * (d / 2 + gap)


def _build_downtown(ib: _IslandBuilder) -> None:
  """Harbour Town: quay, square, office tower, civic buildings and towers.

  Positions are given on the downtown street grid and mapped through
  `ib.cbd_warp`, so buildings follow the bent streets.

  Args:
    ib: The island builder (streets already laid out).
  """
  names = {p.id: p.display_name for p in _SPEC.downtown}
  east, north, south, west = math.pi / 2, math.pi, 0.0, -math.pi / 2

  def frame(gx: float, gz: float) -> tuple[tuple[float, float], float, float]:
    """Map position, rotation and size factor at a downtown grid position."""
    # Inside a block the position is interpolated between the block's four
    # (warped) street corners, so buildings keep their place within a bent or
    # squeezed block; the size factor shrinks them with the block.
    if gx < 85.0:  # the quay strip is not warped
      return (gx, gz), 0.0, 1.0
    bi = min(5, int((gx - 85.0) // 4))
    bj = min(9, max(0, int((gz - 106.0) // 4)))
    x0, z0 = 85.0 + 4.0 * bi, 106.0 + 4.0 * bj
    c00, c10 = ib.cbd_warp(x0, z0), ib.cbd_warp(x0 + 4.0, z0)
    c01, c11 = ib.cbd_warp(x0, z0 + 4.0), ib.cbd_warp(x0 + 4.0, z0 + 4.0)
    ex = (
        (c10[0] + c11[0] - c00[0] - c01[0]) / 2,
        (c10[1] + c11[1] - c00[1] - c01[1]) / 2,
    )
    ez = (
        (c01[0] + c11[0] - c00[0] - c10[0]) / 2,
        (c01[1] + c11[1] - c00[1] - c10[1]) / 2,
    )
    fx, fz = (gx - 87.0 - 4.0 * bi) / 4.0, (gz - 108.0 - 4.0 * bj) / 4.0
    mx = (c00[0] + c10[0] + c01[0] + c11[0]) / 4
    mz = (c00[1] + c10[1] + c01[1] + c11[1]) / 4
    pos = (mx + ex[0] * fx + ez[0] * fz, mz + ex[1] * fx + ez[1] * fz)
    lx = math.hypot(ex[0], ex[1])
    perp = abs(ex[0] * ez[1] - ex[1] * ez[0]) / lx
    size = max(0.45, min(1.0, (lx - 0.7) / 3.3, (perp - 0.7) / 3.3))
    return pos, math.atan2(-ex[1], ex[0]), size

  def fit(kind, gx, gz, w, d, rot, scale=1.0, **kw):
    """Builds at the largest size that fits its (bent) block, or None."""
    (cx, cz), grid_rot, size = frame(gx, gz)
    r = rot + grid_rot
    for f in (size, size * 0.9, size * 0.8, size * 0.7):
      if ib.occ.rect_free(cx, cz, w * f, d * f, r):
        s = scale * f if kind in _ABS_KINDS else scale
        return ib.add_building(kind, cx, cz, w * f, d * f, r, scale=s, **kw)
    return None

  def put(pid, kind, gx, gz, w, d, rot, roof, scale=1.0, anchor=None, **kw):
    b = fit(kind, gx, gz, w, d, rot, scale, **kw)
    if b is None:
      raise ValueError(f'{pid} does not fit its downtown block.')
    if anchor:
      a = frame(*anchor)[0]
    else:
      a = _front(b['rot'], b['d'], b['cx'], b['cz'])
    ib.add_place(
        pid, names[pid], _DOWNTOWN_CATEGORY[pid], _DOWNTOWN, a, b, roof, True
    )
    return b

  # Harbour front (quay strip between the water and the quay avenue).
  put('shopping_plaza', 'arcade', 83.45, 115.0, 3.4, 1.3, east, 0.9)
  put('market', 'market', 83.45, 120.0, 3.2, 1.4, east, 0.7)
  put('ferry_terminal', 'ferry_terminal', 83.45, 126.0, 2.6, 1.4, east, 1.0)
  put('restaurant', 'restaurant', 83.45, 132.0, 2.6, 1.4, east, 0.9)
  ib.add_pier('ferry_pier', (82.6, 126.0), (75.5, 126.0))
  ib.add_pier('quay_pier_n', (82.6, 111.0), (78.0, 111.0))
  ib.add_pier('quay_pier_s', (82.6, 137.5), (78.0, 137.5))
  # Office tower with its floors and The Rooftop.
  tower = fit(
      'office_tower', 87.0, 120.0, 2.5, 2.5, west, tier=5, h=_OFFICE_ROOF
  )
  if tower is None:
    raise ValueError('The office tower does not fit its downtown block.')
  grid_rot = frame(87.0, 120.0)[1]
  floors = (
      ('office_cafeteria', 0.9, (87.0, 121.6), None, south),
      ('office_floor_tech', 2.4, (85.55, 120.6), None, west),
      ('office_floor_finance', 3.9, (85.55, 119.4), None, west),
      ('office_floor_creative', 5.4, (87.0, 118.4), None, north),
      (
          'rooftop_lounge',
          _OFFICE_ROOF + 0.9,
          (87.0, 119.9),
          _OFFICE_ROOF,
          south,
      ),
  )
  for pid, roof, anchor, y_above, rot in floors:
    extra: dict[str, Any] = {'rot': round(rot + grid_rot, 3)}
    if y_above is not None:
      extra['y_above'] = y_above
    ib.add_place(
        pid,
        names[pid],
        _DOWNTOWN_CATEGORY[pid],
        _DOWNTOWN,
        frame(*anchor)[0],
        tower,
        roof,
        pid == 'rooftop_lounge',
        **extra,
    )
  # The square and what stands around it.
  put(
      'town_square',
      'town_square',
      91.0,
      120.0,
      2.9,
      2.9,
      south,
      1.4,
      anchor=(91.0, 120.55),
  )
  put('library', 'university', 91.0, 116.0, 2.6, 1.9, south, 1.6, scale=0.8)
  put('city_hall', 'city_hall', 91.0, 124.0, 2.9, 2.0, north, 1.9)
  put('cafe', 'cafe', 94.05, 119.1, 1.1, 1.3, west, 0.7)
  put('general_store', 'shop', 94.05, 120.9, 1.2, 1.3, west, 0.9)
  put(
      'community_center',
      'plug_b96451c6_night_school',
      95.0,
      124.0,
      2.2,
      2.2,
      north,
      1.0,
  )
  put(
      'medical_clinic',
      'hospital',
      98.8,
      132.2,
      2.2,
      2.2,
      north,
      2.4,
      scale=1.15,
  )
  fit('helipad', 100.35, 130.65, 0.8, 0.8, 0.0)
  put('school', 'school', 103.0, 112.0, 2.8, 2.8, west, 1.0, scale=1.35)

  # Everything else: the skyline. Tall towers at the core and along the
  # harbour front, stepping down to mid-rises at the edge of town.
  for bi, bj in sorted(ib.cbd_blocks):
    if (bi, bj) in _CBD_FIXED_BLOCKS:
      continue
    gx, gz = 87.0 + 4.0 * bi, 108.0 + 4.0 * bj
    core = math.hypot(gx - 90.0, gz - 121.0)
    r = ib.rng.random()
    if core < 9.5 or (core < 15.0 and r < 0.5):
      h = max(3.4, 9.8 - 0.45 * core + ib.rng.uniform(-1.0, 1.5))
      big = fit(
          'tower',
          gx,
          gz,
          2.7,
          2.7,
          0.0,
          zone=2 if r < 0.8 else 1,
          tier=5,
          h=round(h, 2),
          style=ib.rng.randrange(4),
      )
      if big is not None:
        continue
    for ox, oz in ((-0.85, -0.85), (0.85, -0.85), (-0.85, 0.85), (0.85, 0.85)):
      r = ib.rng.random()
      h = 4.4 - 0.15 * core + ib.rng.uniform(-0.8, 1.0)
      if h >= 1.3:
        fit(
            'tower',
            gx + ox,
            gz + oz,
            1.35,
            1.35,
            0.0,
            zone=2 if r < 0.5 else 1,
            tier=4,
            h=round(h, 2),
            style=ib.rng.randrange(4),
        )
      else:
        fit(
            'zoned',
            gx + ox,
            gz + oz,
            1.35,
            1.35,
            0.0,
            zone=2 if r < 0.5 else 1,
            tier=2 if r < 0.75 else 3,
        )


def _build_landmarks(ib: _IslandBuilder) -> None:
  """Places outside the street grid: beach, harbour heads, park, lighthouse."""
  names = {p.id: p.display_name for p in _SPEC.downtown}

  def place(pid, b, anchor, roof, major=True, **extra):
    ib.add_place(
        pid,
        names[pid],
        _DOWNTOWN_CATEGORY[pid],
        _DOWNTOWN,
        anchor,
        b,
        roof,
        major,
        **extra,
    )

  # The Beach and Swell, north of town.
  sx, sz = ib.shore_from(55.0, 67.0, -0.86, -0.5)
  bx, bz = sx + 0.86 * 1.6, sz + 0.5 * 1.6
  rot = math.atan2(-0.86, -0.5)
  b = ib.add_building('beach_club', bx, bz, 3.4, 1.8, rot)
  place('beach', b, (bx - 0.86 * 0.3, bz - 0.5 * 0.3), 0.8)
  got = ib.place_on_road((56.0, 68.0), 'beach_bar', 1.3, 1.1, 8.0)
  if got is None:
    raise ValueError('No lot for swell_bar.')
  place('swell_bar', got[0], got[1], 0.8)

  # Island Park, between town and the lagoon.
  got = ib.place_on_road((97.5, 90.0), 'park', 3.2, 3.2, 8.0, scale=1.6)
  if got is None:
    raise ValueError('No lot for park.')
  place('park', got[0], got[1], 0.9)

  # Chapel above the harbour.
  got = ib.place_on_road((122.0, 113.0), 'church', 1.9, 1.9, 12.0, scale=0.95)
  if got is None:
    raise ValueError('No lot for church.')
  place('church', got[0], got[1], 2.5)

  # Marina on the harbour's north shore; fishing dock on the south shore.
  mx, mz = ib.shore_from(66.0, 101.5, 0.0, 1.0)
  b = ib.add_building('marina', mx, mz + 2.4, 3.6, 4.6, 0.0, mark=False)
  ib.add_pier('marina_pier', (mx, mz - 0.3), (mx, mz + 4.6))
  place('marina', b, (mx, mz + 3.2), 0.6, y_above=0.15)
  fx, fz = ib.shore_from(62.0, 146.5, 0.0, -1.0)
  ib.add_pier('fishing_pier', (fx, fz + 0.3), (fx, fz - 4.2))
  b = ib.add_building(
      'fishery', fx + 1.3, fz + 1.2, 1.4, 1.4, math.pi, scale=0.72
  )
  ib.add_building('fishing_boats', fx, fz - 2.6, 0.01, 0.01, 0.0, mark=False)
  place('fishing_dock', b, (fx, fz - 2.6), 0.7, y_above=0.15)

  # Tidepool Cafe: a deck over the rocks on the western shore.
  tx, tz = ib.shore_from(47.0, 100.0, -1.0, 0.0)
  b = ib.add_building('cafe_deck', tx + 0.5, tz, 1.5, 1.4, -math.pi / 2)
  place('sunset_cafe', b, (tx - 0.25, tz), 0.8, y_above=0.15)
  ib.add_pier('tidepool_deck', (tx + 0.4, tz), (tx - 1.0, tz))

  # The Lighthouse on the southern point, and a lookout on the trail.
  lx, lz = ib.shore_from(182.5, 224.0, 0.25, 1.0)
  lx, lz = lx - 0.25 * 1.6, lz - 1.6
  b = ib.add_building('lighthouse', lx, lz, 1.3, 1.3, 0.0)
  place('lighthouse', b, (lx - 0.6, lz - 0.9), 3.6)
  b = ib.add_building('lookout', 170.2, 216.4, 0.9, 0.9, -math.pi / 2)
  place('lighthouse_hike', b, (170.9, 216.2), 0.6)


def _build_complex(ib: _IslandBuilder, bld: Any, nbr: str, inside: Any) -> None:
  """One residential complex: a single home place and its buildings."""
  cx, cy, rx, ry, _ = _NBR_LAYOUT[nbr]
  _, (ox, oz), count, spec = _COMPLEX[bld.id]
  got = ib.place_on_road(
      (cx + ox * rx, cy + oz * ry), 'courtyard', 1.3, 1.1, 40.0, inside
  )
  if got is None:
    raise ValueError(f'No free lot for {bld.id}.')
  yard, anchor = got
  ib.add_place(
      bld.id,
      bld.display_name,
      'home',
      nbr,
      anchor,
      yard,
      0.7,
      True,
      home_building=bld.id,
      home_units=town_presets.UNITS_PER_TIER[bld.tier],
  )
  built = 0
  for n in range(count):
    kw = dict(spec)
    kind, w, d = kw.pop('kind'), kw.pop('w'), kw.pop('d')
    if 'h' in kw:
      kw['h'] = round(kw['h'] + 0.3 * ((n % 3) - 1), 2)
      kw['style'] = n % 4
    got = ib.place_on_road(
        anchor, kind, w, d, 12.0, inside, complex=bld.id, **kw
    )
    if got is None:
      continue
    built += 1
    if bld.id == 'sunset_apartments' and built == 1:
      pid = 'sunset_apartments_common_room'
      name = {p.id: p.display_name for p in _SPEC.downtown}[pid]
      ib.add_place(pid, name, _DOWNTOWN_CATEGORY[pid], nbr, got[1], got[0], 2.2)
  if built < max(2, count // 2):
    raise ValueError(f'{bld.id}: only {built} of {count} buildings fit.')


def _build_neighbourhood(ib: _IslandBuilder, nbr: str) -> None:
  """Residential complexes, amenities and street housing of a neighbourhood."""
  cx, cy, rx, ry, _ = _NBR_LAYOUT[nbr]

  def inside(x: float, z: float) -> bool:
    return ((x - cx) / (rx * 1.6)) ** 2 + ((z - cy) / (ry * 1.6)) ** 2 <= 1.0

  for bld in _SPEC.buildings:
    if _COMPLEX[bld.id][0] == nbr:
      _build_complex(ib, bld, nbr, inside)

  # Nearest shore to the neighbourhood centre, for the beach access.
  sea_d = np.where(ib.t.land, np.inf, np.hypot(_X - cx, _Y - cy))
  sj, si = divmod(int(np.argmin(sea_d)), _W)
  for k, place in enumerate(town_presets.amenity_places(_SPEC, nbr)):
    suffix = place.id[len(nbr) + 1 :]
    category, kind, w, d, scale, roof = _AMENITY[suffix]
    if suffix == 'beach_access':
      target = (cx + 0.75 * (si + 0.5 - cx), cy + 0.75 * (sj + 0.5 - cy))
    else:
      ang = 2 * math.pi * k / 12 + 0.4
      target = (cx + 0.45 * rx * math.cos(ang), cy + 0.45 * ry * math.sin(ang))
    got = ib.place_on_road(target, kind, w, d, 40.0, inside, scale=scale)
    if got is None:  # neighbourhood is full: the nearest lot outside it
      got = ib.place_on_road(target, kind, w, d, 60.0, scale=scale)
    if got is None:
      raise ValueError(f'No free lot for {place.id}.')
    ib.add_place(
        place.id, place.display_name, category, nbr, got[1], got[0], roof
    )

  # Line the streets with unnamed houses of the tiers that live here (scenery;
  # the residential complexes above are the only home places).
  tiers = [
      tr for tr in town_presets.TIERS if nbr in _SPEC.tier_neighborhoods[tr]
  ]
  mix: list[tuple[str, int, int, float, float]] = []
  for tr in tiers:
    mix.extend(_SCENERY[tr])
  skip = 0.45 if all(tr in ('upper', 'elite') for tr in tiers) else 0.1
  arr = ib._cand_arr  # pylint: disable=protected-access
  assert arr is not None
  r2 = ((arr[:, 0] - cx) / (rx * 1.6)) ** 2 + (
      (arr[:, 1] - cy) / (ry * 1.6)
  ) ** 2
  placed = 0
  for k in np.argsort(r2, kind='stable'):
    if r2[k] > 1.0 or placed >= _MAX_HOUSES:
      break
    if ib.rng.random() < skip:
      continue
    kind, zone, tier, w, d = ib.rng.choice(mix)
    if ib.try_lot(int(k), kind, w, d, zone=zone, tier=tier) is not None:
      placed += 1


def _surface_and_vegetation(
    t: _Terrain, ib: _IslandBuilder, rs: np.random.RandomState
) -> tuple[np.ndarray, np.ndarray]:
  """Per-cell ground cover and vegetation codes."""
  n_veg = _fbm(rs, 9.0, 4)
  n_patch = _fbm(rs, 26.0, 3)
  e, land = t.elev, t.land
  surf = np.full((_H, _W), _S_GRASS, np.int32)
  beach = np.clip(t.beach, 0, 1)
  occ = ib.occ.cell_fraction()
  built = ndimage.distance_transform_edt(
      occ < 0.15
  )  # cells from anything built
  town_w = np.max([_nbr_weight(n) for n in _NBR_LAYOUT], axis=0)
  forest = land & (e > 6) & (n_veg > -0.3) & (ib.slope < 30)
  surf[forest] = _S_FOREST
  surf[land & (_X > 226) & (e < 60) & (n_veg < 0.1)] = _S_SCRUB
  fields = (
      land
      & (e < 26)
      & (ib.slope < 3.5)
      & (town_w < 0.2)
      & (n_patch > 0.05)
      & (
          (_blob(128, 86, 15, 10) > 0.4)
          | (_blob(250, 126, 9, 15) > 0.4)
          | (_blob(128, 166, 12, 9) > 0.4)
          | (_blob(76, 78, 9, 9) > 0.45)
      )
  )
  surf[fields] = _S_FIELD
  surf[land & (town_w > 0.3) & (built < 2.6 + 1.5 * n_patch)] = _S_LAWN
  surf[land & (t.marsh > 0.35) & (e < 4.5)] = _S_MARSH
  surf[land & (_blob(97.5, 88.5, 6, 5) > 0.5)] = _S_PARK
  crag = (
      (ib.slope > 30) | (e > 335) | ((t.cliff > 0.4) & (t.d_in < 2.6) & (e > 6))
  )
  surf[land & crag] = _S_ROCK
  surf[land & (e < 3.4) & (beach > 0.22) & (t.d_in < 5.0)] = _S_SAND
  surf[land & (e < 1.7) & (t.cliff < 0.3) & (t.marsh < 0.35)] = _S_SAND
  cbd = _cbd_weight() > 0.5
  surf[land & cbd & (built < 3.0)] = _S_LAWN
  surf[land & cbd & (built < 1.2)] = _S_PAVED
  surf[108:141, 82:85] = _S_QUAY
  coral = t.lagoon & (n_patch > 0.34)
  surf[(t.reef | coral) & ~land] = _S_REEF
  stacks = ~land & (t.cliff > 0.5) & (t.d_out < 2.6) & (n_patch > 0.2)
  surf[stacks] = _S_SEAROCK

  free = land & (occ < 0.1) & (ib.road_mode == 0)
  veg = np.zeros((_H, _W), np.int32)
  dens = np.clip(np.floor((n_veg + 0.4) * 4.2), 1, 3).astype(np.int32)
  veg = np.where(
      free & (surf == _S_FOREST) & (e < 150), _V_BROAD * 4 + dens, veg
  )
  veg = np.where(
      free & (surf == _S_FOREST) & (e >= 150),
      _V_HIGH * 4 + np.minimum(dens, 2),
      veg,
  )
  veg = np.where(
      free & (surf == _S_GRASS) & (n_patch > 0.05), _V_BROAD * 4 + 1, veg
  )
  veg = np.where(
      free & (surf == _S_SCRUB) & (n_patch > -0.15), _V_SHRUB * 4 + 1, veg
  )
  veg = np.where(
      free & (surf == _S_MARSH) & (n_patch > 0.0), _V_SHRUB * 4 + 2, veg
  )
  veg = np.where(free & (surf == _S_FIELD), _V_GROVE * 4 + 1, veg)
  veg = np.where(free & (surf == _S_PARK), _V_BROAD * 4 + 2, veg)
  veg = np.where(
      free & (surf == _S_LAWN) & (n_patch > -0.3), _V_PALM * 4 + 1, veg
  )
  veg = np.where(
      free & (surf == _S_LAWN) & (n_patch > 0.2), _V_BROAD * 4 + 1, veg
  )
  back_beach = (
      free
      & (t.d_in > 1.2)
      & (t.d_in < 6.5)
      & (e < 14)
      & (beach > 0.15)
      & (surf != _S_ROCK)
      & (surf != _S_SAND)
  )
  veg = np.where(back_beach, _V_PALM * 4 + 2, veg)
  veg = np.where(surf == _S_ROCK, 0, veg)
  return surf, veg


def _flatten_road_corridors(t: _Terrain, roads: list[_Road]) -> None:
  """Eases the terrain along each road so road ribbons sit on the ground."""
  num = np.zeros((_H, _W))
  den = np.zeros((_H, _W))
  for road in roads:
    if road.mode in (0, 4):
      continue
    pts = _resample(list(road.pts), 0.5)
    hs = np.array(
        [t.elev[min(_H - 1, int(z)), min(_W - 1, int(x))] for x, z in pts]
    )
    hs = np.where(hs < 0.6, np.nan, hs)
    k = np.ones(7) / 7.0
    good = ~np.isnan(hs)
    sm = np.convolve(np.where(good, hs, 0.0), k, 'same') / np.maximum(
        np.convolve(good.astype(float), k, 'same'), 1e-6
    )
    for (x, z), h, ok in zip(pts, sm, good):
      if not ok:
        continue
      i0, j0 = int(x), int(z)
      for j in range(max(0, j0 - 2), min(_H, j0 + 3)):
        for i in range(max(0, i0 - 2), min(_W, i0 + 3)):
          w = max(0.0, 1.0 - math.hypot(i + 0.5 - x, j + 0.5 - z) / 2.2)
          num[j, i] += w * h
          den[j, i] += w
  w = np.clip(den, 0.0, 1.0) * t.land
  target = num / np.maximum(den, 1e-6)
  t.elev[:] = np.where(w > 0, t.elev * (1.0 - w) + target * w, t.elev)


def _flat(pts: list[tuple[float, float]]) -> list[float]:
  out: list[float] = []
  for x, z in pts:
    out.extend((round(x, 2), round(z, 2)))
  return out


def _vehicles(ib: _IslandBuilder) -> list[dict[str, Any]]:
  """Decorative traffic: the ferry, boats and a few cars (scenery only)."""
  out: list[dict[str, Any]] = []

  def add(kind, layer, pts, speed, **kw):
    v = {
        'id': 9000 + len(out),
        'kind': kind,
        'layer': layer,
        'pts': _flat(pts),
        'speed': speed,
    }
    v.update(kw)
    out.append(v)

  add(
      'ferry',
      'water',
      [
          (74.5, 126.0),
          (58.0, 126.0),
          (40.0, 124.0),
          (22.0, 122.0),
          (4.0, 116.0),
      ],
      0.3,
  )
  add(
      'sailboat',
      'water',
      [
          (136, 22),
          (150, 17),
          (172, 15),
          (196, 17),
          (214, 22),
          (196, 27),
          (168, 30),
          (146, 28),
          (136, 22),
      ],
      0.12,
      loop=True,
  )
  add(
      'sailboat',
      'water',
      [(40, 60), (30, 72), (24, 90), (30, 74), (40, 60)],
      0.1,
      loop=True,
      colorIndex=3,
  )
  add(
      'sailboat',
      'water',
      [(60, 118), (48, 122), (40, 130), (52, 132), (64, 126), (60, 118)],
      0.08,
      loop=True,
      colorIndex=2,
  )
  add(
      'tug',
      'water',
      [(62, 136), (46, 132), (26, 136), (14, 150), (12, 176)],
      0.16,
  )
  add(
      'tug',
      'water',
      [(298, 96), (304, 120), (300, 150), (304, 122), (298, 96)],
      0.12,
      loop=True,
  )
  mains = [r for r in ib.roads if r.mode == 3]
  for k in range(16):
    r = mains[(k * 5) % len(mains)]
    add(
        'truck' if k % 6 == 0 else 'car',
        'road',
        r.pts,
        0.75 + 0.1 * (k % 4),
        colorIndex=k % 8,
        phase=round(ib.rng.random(), 3),
    )
  return out


def build_island_atlas(atlas_id: str, seed: int) -> dict[str, Any]:
  """Builds the Concordia Island 3D atlas JSON."""
  if set(_NBR_LAYOUT) != set(town_presets.neighborhood_ids(_SPEC)):
    raise ValueError('Neighbourhood layout does not match the TownSpec.')
  if {a.suffix for a in _SPEC.amenities} != set(_AMENITY):
    raise ValueError('Amenity table does not match the TownSpec.')
  for bld in _SPEC.buildings:
    if bld.id not in _COMPLEX:
      raise ValueError(f'No complex layout for {bld.id}.')
    if _COMPLEX[bld.id][0] not in _SPEC.tier_neighborhoods[bld.tier]:
      raise ValueError(f'{bld.id} is sited outside its tier neighbourhoods.')
  if {p.id for p in _SPEC.downtown} != set(_DOWNTOWN_CATEGORY):
    raise ValueError('Downtown place table does not match the TownSpec.')

  rs = np.random.RandomState(seed)
  rng = random.Random(seed)
  t = _build_terrain(seed)
  ib = _IslandBuilder(t, rng)
  ib.init_warp(rs)
  ib.cbd_streets()
  ib.route_arterials()
  for nbr in _NBR_LAYOUT:
    ib.local_streets(nbr)
  _flatten_road_corridors(t, ib.roads)
  gy, gx = np.gradient(t.elev)
  ib.slope = np.hypot(gx, gy)
  ib.collect_candidates()
  _build_downtown(ib)
  _build_landmarks(ib)
  for nbr in _NBR_LAYOUT:
    _build_neighbourhood(ib, nbr)
  # Scenery that is not a place: wind turbines on the windward ridge.
  for wx, wz in ((281.0, 138.0), (279.5, 146.0), (276.0, 156.0)):
    if ib.buildable(wx, wz, 30.0, 1.0):
      ib.add_building('wind_farm', wx, wz, 2.0, 2.0, 0.6)
  surf, veg = _surface_and_vegetation(t, ib, rs)

  placed = {p['id'] for p in ib.places}
  missing = sorted(
      {p.id for p in town_presets.all_public_places(_SPEC)} - placed
  )
  if missing:
    raise ValueError(f'TownSpec places with no building on the map: {missing}')

  # Each residential complex is one place whose id is the building id, so home
  # units (`<building>_unit_<n>`) resolve to it without sim_ids.
  no_home = sorted({b.id for b in _SPEC.buildings} - placed)
  if no_home:
    raise ValueError(f'Residential complexes missing from the map: {no_home}')
  # The simulation also gives every residential building a common space
  # (`<building>_common`, sim/locations.py get_common_space): it is the
  # complex's courtyard here.
  sim_ids: dict[str, str] = {
      locations_lib.get_common_space(bld.id): bld.id for bld in _SPEC.buildings
  }

  display = town_presets.neighborhood_display(_SPEC)
  districts = [{
      'id': _DOWNTOWN,
      'name': _SPEC.downtown_heading.title(),
      'color': '#3b82f6',
      'label_anchor': [93.0, 121.0],
      'polys': [],
  }]
  for nbr, (cx, cy, _, _, _) in _NBR_LAYOUT.items():
    districts.append({
        'id': nbr,
        'name': display[nbr],
        'color': _NBR_COLOR[nbr],
        'label_anchor': [cx, cy],
        'polys': [],
    })

  roads = [
      {
          'id': r.rid,
          'name': r.name,
          'class': _ROAD_CLASS.get(r.mode, 'trail'),
          'geometry': [[round(x, 2), round(z, 2)] for x, z in r.pts],
          'shield': None,
      }
      for r in ib.roads
  ]
  road_paths = [
      {'c': r.mode, 'w': _ROAD_W[r.mode], 't': int(r.town), 'p': _flat(r.pts)}
      for r in ib.roads
  ]
  return {
      'meta': {
          'id': atlas_id,
          'display_name': _SPEC.display_name,
          'tagline': 'Concordia Island 3D (make_island_world)',
          'bounds': [0, 0, _W, _H],
          'km_across': round(_W * _CELL_M / 1000.0, 3),
          'north_up': True,
          'synthetic': False,
          'season': 'summer',
          'people_scale': 1.6,
          'sun': {'rise': 6.1, 'set': 18.7, 'noon_el': 72},
          'home_place': 'town_square',
          'overview_cam': {
              'cx': 162.0,
              'cz': 128.0,
              'dist_cells': 320.0,
              'azim': 2.2,
              'elev': 0.6,
          },
          'lod_edges': [3600, 1500, 560],
          'fog': [5200, 30000],
          'road_max': 12000,
          'detour_max': 6.0,
          'place_cam': 300,
          'district_cam': 760,
      },
      'citysim': {
          'style': 'island',
          'width': _W,
          'height': _H,
          'mapSeed': seed,
          'elev_land': round(_ELEV_EXAG / _CELL_M, 5),
          'elev_sea': round(1.0 / _CELL_M, 5),
          'bridge_y': 0.16,
          'elevation_m': [round(float(v), 2) for v in t.elev.ravel()],
          'zone': [0] * (_W * _H),
          'surface': [int(v) for v in surf.ravel()],
          'veg': [int(v) for v in veg.ravel()],
          'farmCells': [],
          'roadMode': [int(v) for v in ib.road_mode.ravel()],
          'roadBridge': [int(v) for v in ib.deck.ravel()],
          'road_paths': road_paths,
          'buildings': ib.buildings,
          'vehicles': _vehicles(ib),
      },
      'terrain': [],
      'roads': roads,
      'districts': districts,
      'places': ib.places,
      'buildings': [],
      'features': [],
      'interiors': {},
      'aliases': {},
      'sim_ids': sim_ids,
      'source': (
          'make_island_world.py (geography from sim/towns/concordia_island.py)'
      ),
  }


# ----------------------------------------------------------------------------
# SYNTHETIC residents (a preview fixture, not a simulation run)
# ----------------------------------------------------------------------------
_FIRST = (
    'Kai',
    'Leilani',
    'Mateo',
    'Sina',
    'Tavita',
    'Mele',
    'Ioane',
    'Hina',
    'Nalu',
    'Lani',
    'Tama',
    'Moana',
    'Keoni',
    'Ana',
    'Rangi',
    'Talia',
    'Manu',
    'Vai',
    'Koa',
    'Noelani',
    'Sefa',
    'Lupe',
    'Makoa',
    'Iolana',
    'Tevita',
    'Alana',
    'Pono',
    'Mahina',
    'Kekoa',
    'Losa',
    'Aroha',
    'Fetu',
)
_LAST = (
    'Kealoha',
    'Tanaka',
    'Faleafa',
    'Mahoe',
    'Santos',
    'Tuilagi',
    'Kahale',
    'Reyes',
    'Nakamura',
    'Palakiko',
    'Leota',
    'Akana',
    'Fonoti',
    'Kamaka',
    'Delacruz',
    'Tago',
    'Waialae',
    'Sopoaga',
    'Kanoho',
    'Matagi',
    'Ioane',
    'Lauina',
    'Pahia',
    'Seumalo',
    'Kapule',
)
_ITEMS = (
    'white t-shirt',
    'black hoodie',
    'scarf',
    'sunglasses',
    'watch',
    'tote bag',
    'laptop',
    'phone',
    'cap',
    'paperback book',
    'umbrella',
)
_SHOPPING = (
    'tote bag',
    'umbrella',
    'sunglasses',
    'scarf',
    'cap',
    'paperback book',
)


def _sim_time(tick: int) -> str:
  day = _DAY0 + dt.timedelta(days=tick // _TPD)
  h = 7 + 2 * (tick % _TPD)
  return (
      f"{day.strftime('%A, %B')} {day.day}, {h % 12 or 12}:00 "
      f"{'AM' if h < 12 else 'PM'}"
  )


def build_synthetic_history(
    atlas: dict[str, Any], seed: int, n_agents: int, days: int
) -> dict[str, Any]:
  """SYNTHETIC residents, schedules, conversations and purchases."""
  rng = random.Random(seed)
  atlas_id = atlas['meta']['id']
  place_ids = {p['id'] for p in atlas['places']}
  src = f'SYNTHETIC schedule (make_island_world, seed {seed})'
  tiers = list(town_presets.TIERS)
  by_tier = town_presets.building_for_tier(_SPEC)
  names: list[str] = []
  while len(names) < n_agents:
    nm = f'{rng.choice(_FIRST)} {rng.choice(_LAST)}'
    if nm not in names:
      names.append(nm)

  people: dict[str, dict[str, Any]] = {}
  agents: dict[str, Any] = {}
  free_units = {
      tr: rng.sample(
          range(1, town_presets.UNITS_PER_TIER[tr] + 1),
          town_presets.UNITS_PER_TIER[tr],
      )
      for tr in tiers
  }
  total_units = sum(town_presets.UNITS_PER_TIER[tr] for tr in tiers)
  if n_agents > total_units:
    raise ValueError(
        f'--island_agents={n_agents} exceeds the {total_units} homes in'
        f' {_SPEC.name}.'
    )
  i = 0
  while i < len(names):
    open_tiers = [tr for tr in tiers if free_units[tr]]
    if not open_tiers:
      raise ValueError(f'No free homes left for {len(names) - i} residents.')
    tier = rng.choices(
        open_tiers, [len(free_units[tr]) for tr in open_tiers]
    )[0]
    home = f'{by_tier[tier].id}_unit_{free_units[tier].pop()}'
    nbr = town_presets.neighborhood_for_home(_SPEC, home)
    household = names[i : i + (2 if rng.random() < 0.3 else 1)]
    for nm in household:
      people[nm] = {
          'home': home,
          'nbr': nbr,
          'work': rng.choice(list(_SPEC.occupations[tier])),
          'outgoing': rng.random(),
          'local': rng.random() < 0.24,
          'housemates': [o for o in household if o != nm],
      }
      agents[nm] = {
          'home': home,
          'inventory': {it: 1 for it in rng.sample(_ITEMS, rng.randint(1, 4))},
          'acquired_tick': {},
      }
    i += len(household)
  order = names[:]
  rng.shuffle(order)
  for g in range(0, len(order), 4):
    grp = order[g : g + 4]
    for nm in grp:
      people[nm]['friends'] = [o for o in grp if o != nm] + people[nm][
          'housemates'
      ]

  lunch = (
      'office_cafeteria',
      'cafe',
      'restaurant',
      'market',
      'town_square',
      'general_store',
  )
  errands = (
      'general_store',
      'shopping_plaza',
      'market',
      'library',
      'medical_clinic',
  )
  evening = (
      'swell_bar',
      'rooftop_lounge',
      'restaurant',
      'sunset_cafe',
      'community_center',
      'town_square',
  )
  outdoors = (
      'beach',
      'park',
      'marina',
      'fishing_dock',
      'lighthouse_hike',
      'lighthouse',
      'town_square',
  )
  for pid in lunch + errands + evening + outdoors:
    if pid not in place_ids:
      raise ValueError(f'Synthetic schedule uses unknown place {pid!r}.')

  def local(p: dict[str, Any], *suffixes: str) -> str:
    return f"{p['nbr']}_{rng.choice(suffixes)}"

  def where(nm: str, tick: int) -> str:
    p = people[nm]
    slot, day = tick % _TPD, tick // _TPD
    weekday = (_DAY0 + dt.timedelta(days=day)).weekday()
    r, out = rng.random(), float(p['outgoing'])
    if weekday < 5 and p['local'] and slot in (1, 2, 3, 4):
      if r < 0.4:
        return p['home']
      return local(
          p,
          'corner_store',
          'plate_lunch',
          'laundromat',
          'daycare',
          'community_hall',
          'beach_access',
          'surf_shop',
      )
    if weekday < 5:
      if slot == 0:
        return (
            p['home']
            if r > 0.25
            else local(p, 'bus_stop', 'plate_lunch', 'fish_stall')
        )
      if slot in (1, 3):
        return p['work'] if r > 0.08 else 'cafe'
      if slot == 2:
        return p['work'] if r > 0.45 else rng.choice(lunch)
      if slot == 4:
        if r < 0.6:
          return p['work']
        return (
            rng.choice(errands)
            if r < 0.8
            else local(p, 'corner_store', 'laundromat', 'barber', 'daycare')
        )
      if slot == 5:
        if r < 0.3 + 0.3 * out:
          return rng.choice(outdoors[:4])
        if r < 0.75:
          return local(
              p,
              'beach_access',
              'surf_shop',
              'plate_lunch',
              'community_hall',
              'corner_store',
          )
        return p['home']
      if slot == 6:
        if r < 0.2 + 0.4 * out:
          return rng.choice(evening)
        return local(p, 'dive_bar', 'community_hall') if r < 0.7 else p['home']
      return rng.choice(evening[:2]) if r < 0.14 * out else p['home']
    if slot == 0:
      if weekday == 5 and r < 0.35:
        return 'market'
      return p['home'] if r > 0.2 else local(p, 'fish_stall', 'beach_access')
    if slot == 1 and weekday == 6 and r < 0.3:
      return 'church' if r < 0.12 else local(p, 'chapel')
    if slot in (1, 2, 3, 4):
      if r < 0.5 + 0.3 * out:
        return rng.choice(outdoors)
      if r < 0.85:
        return local(
            p, 'beach_access', 'plate_lunch', 'surf_shop', 'community_hall'
        )
      return p['home']
    if slot == 5:
      return (
          rng.choice(('beach', 'swell_bar', 'sunset_cafe', 'park'))
          if r < 0.5
          else p['home']
      )
    if slot == 6:
      return rng.choice(evening) if r < 0.3 + 0.45 * out else p['home']
    return rng.choice(evening[:2]) if r < 0.2 * out else p['home']

  category = {p['id']: p['category'] for p in atlas['places']}
  p_names = {p['id']: p['name'] for p in atlas['places']}
  nt = days * _TPD
  ticks = []
  conv_id = 0
  agent_memories: dict[str, list[dict[str, Any]]] = {
      nm: [{
          'tick': -1,
          'time': 'Formative',
          'kind': 'formative',
          'place': people[nm]['home'],
          'text': (
              f'[SYNTHETIC] Islander living at {people[nm]["home"]};'
              ' synthetic preview persona (not a real simulation run).'
          ),
      }]
      for nm in names
  }
  for tk in range(nt):
    row = {}
    t_str = _sim_time(tk)
    for nm in names:
      loc = where(nm, tk)
      row[nm] = [loc, src, 0]
      if tk % 2 == 0 or '_unit_' not in loc:
        pname = p_names.get(loc.split('_unit_')[0], loc)
        agent_memories[nm].append({
            'tick': tk,
            'time': t_str,
            'kind': 'observation',
            'place': loc,
            'text': f'[SYNTHETIC] At {pname} ({t_str}).',
        })
      if category.get(loc) in ('retail', 'grocery') and rng.random() < 0.4:
        item = rng.choice(_SHOPPING)
        if item not in agents[nm]['inventory']:
          agents[nm]['inventory'][item] = 1
          agents[nm]['acquired_tick'][item] = tk
    at: dict[str, list[str]] = {}
    for nm, (loc, _, _) in row.items():
      at.setdefault(loc, []).append(nm)
    convs = []
    for loc, here in at.items():
      rng.shuffle(here)
      taken: set[str] = set()
      pname = p_names.get(loc, loc)
      for nm in here:
        if nm in taken or rng.random() > 0.5:
          continue
        mates = [
            f for f in people[nm]['friends'] if f in here and f not in taken
        ]
        others = [
            o for o in here if o != nm and o not in taken and o not in mates
        ]
        grp = [nm] + mates[: rng.randint(1, 2)]
        if len(grp) == 1 and others and '_unit_' not in loc:
          grp.append(rng.choice(others))
        if len(grp) < 2:
          continue
        taken.update(grp)
        conv_id += 1
        n_turns = rng.randint(2, 6)
        utts = [
            [
                grp[k % len(grp)],
                (
                    f'[SYNTHETIC] Turn {k + 1} at {pname}: talking with'
                    f' {grp[(k + 1) % len(grp)].split()[0]}.'
                ),
            ]
            for k in range(n_turns)
        ]
        for p_nm in grp:
          others_str = ', '.join(x for x in grp if x != p_nm)
          agent_memories[p_nm].append({
              'tick': tk,
              'time': t_str,
              'kind': 'social',
              'place': loc,
              'text': f'[SYNTHETIC] Spoke with {others_str} at {pname}.',
          })
        convs.append({
            'id': conv_id,
            'location': loc,
            'participants': grp,
            'turns': n_turns,
            'max_turns': 16,
            'active': tk == nt - 1,
            'utterances': utts,
        })
    ticks.append({
        'tick': tk,
        'time': t_str,
        'agents': row,
        'conversations': convs,
    })

  return {
      'xid': f'synthetic_{atlas_id}',
      'synthetic': True,
      'source': (
          'make_island_world.py (SYNTHETIC: invented residents and movement, '
          'not a real simulation run)'
      ),
      'current_tick': nt - 1,
      'max_ticks': nt,
      'evidence_ticks': list(range(nt)),
      'stats': {'agents': len(names), 'conversations': conv_id},
      'agents': agents,
      'agent_memories': agent_memories,
      'ticks': ticks,
  }


def export_island_atlas(
    atlas_id: str, out_dir: str, seed: int | None = None
) -> str:
  """Writes atlas_<atlas_id>.json; returns the path."""
  os.makedirs(out_dir, exist_ok=True)
  atlas = build_island_atlas(atlas_id, _SEED.value if seed is None else seed)
  path = os.path.join(out_dir, f'atlas_{atlas_id}.json')
  with open(path, 'w') as f:
    json.dump(atlas, f, separators=(',', ':'))
  cs = atlas['citysim']
  print(
      f'wrote {path}: {cs["width"]}x{cs["height"]} cells, '
      f'{len(cs["buildings"])} buildings, {len(atlas["roads"])} roads, '
      f'{len(atlas["places"])} places, {len(atlas["sim_ids"])} sim_ids'
  )
  return path


def main(argv):
  del argv
  out_dir = str(flags.FLAGS.out_dir)
  path = export_island_atlas(ATLAS_ID, out_dir)
  if _ATLAS_ONLY.value:
    return
  with open(path) as f:
    atlas = json.load(f)
  hist = build_synthetic_history(atlas, _SEED.value, _AGENTS.value, _DAYS.value)
  h_path = os.path.join(out_dir, f"history_{hist['xid']}.json")
  with open(h_path, 'w') as f:
    json.dump(hist, f, separators=(',', ':'))
  print(
      f'wrote {h_path}: {len(hist["agents"])} SYNTHETIC residents, '
      f'{hist["max_ticks"]} ticks, {hist["stats"]["conversations"]} '
      'SYNTHETIC conversations'
  )
  print(f'view: ?xid={hist["xid"]}&atlas={ATLAS_ID}')


if __name__ == '__main__':
  app.run(main)
