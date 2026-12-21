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
r"""Exports a local Concordia Island run folder to a World3D history JSON.

Reads local `*_memories.json` files (such as those in `data/paper_runs/` or
saved by local simulation runs) and writes `history_<run_name>.json` for
`ui/world3d/index.html`, with zero external database dependencies.

Usage:
  python -m examples.concordia_island.ui.world3d.export_local_run \
      --run_dir=<path_to_run_folder> \
      --out_dir=/tmp/world3d \
      --run_name=paper_job_loss
"""

import argparse
import collections
import datetime as dt
import glob
import json
import os
import re
from typing import Any


_TAG_RE = re.compile(
    r'^// (\S+) \[([A-Za-z]+),'
    r' (January|February|March|April|May|June|July|August|September|October|'
    r'November|December)'
    r' (\d+)(?:st|nd|rd|th)?, (\d+):(\d\d) (AM|PM)\]'
)
_UNIT_RE = re.compile(r'^[a-z0-9_]+_unit_\d+$')
_MEMORY_TAG_PREFIX_RE = re.compile(r'^\[[a-z_ ]+\]\s+(?=// )')
_MONTHS = {
    'January': 1,
    'February': 2,
    'March': 3,
    'April': 4,
    'May': 5,
    'June': 6,
    'July': 7,
    'August': 8,
    'September': 9,
    'October': 10,
    'November': 11,
    'December': 12,
}
_TICKS_PER_DAY = 8
_START_HOUR = 7
_DAY0 = dt.date(2026, 1, 1)


def _sim_time(tick: int) -> str:
  day = _DAY0 + dt.timedelta(days=tick // _TICKS_PER_DAY)
  hour = _START_HOUR + 2 * (tick % _TICKS_PER_DAY)
  ampm = 'AM' if hour < 12 else 'PM'
  h12 = hour % 12 or 12
  return f"{day.strftime('%A, %B')} {day.day}, {h12}:00 {ampm}"


def _tag_to_tick(match: re.Match[str]) -> int | None:
  """Converts a matched observation timestamp tag into a simulation tick."""
  month = _MONTHS.get(match.group(3), 1)
  dom = int(match.group(4))
  year = _DAY0.year + (1 if month < _DAY0.month else 0)
  try:
    day = (dt.date(year, month, dom) - _DAY0).days
  except ValueError:
    return None
  if day < 0:
    return None
  hour = int(match.group(5)) % 12 + (12 if match.group(7) == 'PM' else 0)
  if hour < _START_HOUR:
    # Late-night activity (e.g. 1:00 AM) belongs to the previous simulated
    # day's last waking slot, not to 7:00 AM of the same date.
    if day == 0:
      return None
    return day * _TICKS_PER_DAY - 1
  slot = min(_TICKS_PER_DAY - 1, (hour - _START_HOUR) // 2)
  return day * _TICKS_PER_DAY + slot


def _obs_kind(text: str) -> str:
  low = text.lower()
  if '[journal]' in low or '[interaction_note]' in low:
    return 'reflection'
  if '[social]' in low or '[direct message' in low:
    return 'social'
  return 'observation'


def export_local_run(run_dir: str, out_dir: str, run_name: str) -> str:
  """Converts local `*_memories.json` logs into `history_<run_name>.json`."""
  mem_files = sorted(glob.glob(os.path.join(run_dir, '*_memories.json')))
  if not mem_files:
    raise FileNotFoundError(
        f'No *_memories.json files found in {run_dir}.'
    )

  homes: dict[str, str] = {}
  evidence: dict[str, dict[int, tuple[str, str]]] = collections.defaultdict(
      dict
  )
  agent_memories: dict[str, list[dict[str, Any]]] = collections.defaultdict(
      list
  )
  max_tick = 0

  for path in mem_files:
    with open(path, encoding='utf-8') as f:
      data = json.load(f)
    fallback_name = (
        os.path.basename(path).replace('_memories.json', '').replace('_', ' ')
    )
    if isinstance(data, dict):
      agent = (
          data.get('agent')
          or data.get('agent_name')
          or data.get('name')
          or fallback_name.title()
      )
      if data.get('home_location'):
        homes[agent] = str(data['home_location'])
      raw_memories = data.get('memories') or data.get('observations') or []
    elif isinstance(data, list):
      agent = fallback_name.title()
      raw_memories = data
    else:
      raise ValueError(f'{path}: expected a JSON object or list.')
    seen = set()
    for item in raw_memories:
      text = item if isinstance(item, str) else str(item.get('text', ''))
      text = ' '.join(text.split())
      # Memory banks prefix observations with a tag, e.g.
      # '[observation] // market [Thursday, January 1st, 9:00 AM]: ...'.
      text = _MEMORY_TAG_PREFIX_RE.sub('', text)
      if not text:
        continue
      match = _TAG_RE.match(text)
      if match is not None:
        parsed_tick = _tag_to_tick(match)
        tick = parsed_tick if parsed_tick is not None else 0
        place = match.group(1)
        body = text[match.end() :].lstrip(': ').strip() or text
        max_tick = max(max_tick, tick)
        if _UNIT_RE.match(place) and agent not in homes:
          homes[agent] = place
        # Unplaceable timestamps (before the first tick) are kept as memories
        # but never used as location evidence.
        if place != 'marketplace' and parsed_tick is not None:
          evidence[agent][tick] = (place, 'observation tag')
      else:
        tick = int(item.get('tick', 0)) if isinstance(item, dict) else 0
        place = str(item.get('place', '')) if isinstance(item, dict) else ''
        body = text
        max_tick = max(max_tick, tick)

      key = (tick, body[:120])
      if key not in seen:
        seen.add(key)
        agent_memories[agent].append({
            'tick': tick,
            'time': 'Formative' if tick < 0 else _sim_time(tick),
            'kind': _obs_kind(body),
            'place': place,
            'text': body,
        })

  all_agents = sorted(set(agent_memories) | set(homes))
  for ag in all_agents:
    homes.setdefault(ag, 'town_square')
    agent_memories[ag].sort(key=lambda m: m['tick'])

  ticks = []
  last_loc = {ag: homes[ag] for ag in all_agents}
  last_ev_tick = {ag: -1 for ag in all_agents}
  evidence_ticks = set()

  for tick in range(max_tick + 1):
    tick_agents = {}
    for ag in all_agents:
      if tick in evidence[ag]:
        loc, why = evidence[ag][tick]
        last_loc[ag] = loc
        last_ev_tick[ag] = tick
        evidence_ticks.add(tick)
        tick_agents[ag] = [loc, why, 0]
      else:
        age = -1 if last_ev_tick[ag] < 0 else tick - last_ev_tick[ag]
        why = (
            'no evidence yet - shown at home' if age < 0 else 'carried forward'
        )
        tick_agents[ag] = [last_loc[ag], why, age]
    ticks.append({
        'tick': tick,
        'time': _sim_time(tick),
        'agents': tick_agents,
        'conversations': [],
    })

  history = {
      'xid': run_name,
      'synthetic': False,
      'current_tick': max_tick,
      'max_ticks': max_tick,
      'evidence_ticks': sorted(evidence_ticks),
      'stats': {'agents': len(all_agents), 'ticks': len(ticks)},
      'agents': {
          ag: {'home': homes[ag], 'inventory': {}, 'acquired_tick': {}}
          for ag in all_agents
      },
      'ticks': ticks,
      'agent_memories': dict(agent_memories),
  }

  os.makedirs(out_dir, exist_ok=True)
  out_path = os.path.join(out_dir, f'history_{run_name}.json')
  with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(history, f, separators=(',', ':'))
  return out_path


def main() -> None:
  """CLI entrypoint for exporting a local run directory to World3D JSON."""
  parser = argparse.ArgumentParser(
      description='Export a local Concordia Island run folder to World3D JSON.'
  )
  parser.add_argument('--run_dir', required=True, help='Local run directory.')
  parser.add_argument(
      '--out_dir', default='/tmp/world3d', help='Output directory.'
  )
  parser.add_argument(
      '--run_name',
      default='local_run',
      help='Name for history_<run_name>.json.',
  )
  args = parser.parse_args()
  out_path = export_local_run(args.run_dir, args.out_dir, args.run_name)
  print(f'Wrote {out_path}', flush=True)


if __name__ == '__main__':
  main()
