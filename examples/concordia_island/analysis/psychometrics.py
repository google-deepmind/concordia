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
r"""Psychometric reliability and shock-response summaries for run folders.

For every Likert subscale (task + dimension, e.g. `bfi10.extraversion`) this
reports pre- vs. post-shock means, one-way ICC(1,1) across residents, and
Cronbach's alpha. Alpha is computed per unidimensional subscale on item
vectors aligned by item statement, with reverse-keyed items re-scored using
the item definitions in `sim/experience_reflection.py`; observations missing
any item of the subscale are dropped (complete cases only).

Works on bundled `data/paper_runs/` folders and on `run.py --output_dir`
folders (see `analysis/run_loader.py`).

Usage:
  python -m examples.concordia_island.analysis.psychometrics \
      --run_dir=<path_to_run_folder> \
      --shock_tick=40
"""

import argparse
import collections
from collections.abc import Mapping, Sequence
import json
import math
import statistics
from typing import Any

from examples.concordia_island.analysis import run_loader

# task -> statement -> (dimension, reverse_scored, number of scale points)
ItemSpecs = dict[str, dict[str, tuple[str, bool, int]]]


def likert_item_specs() -> ItemSpecs:
  """Item metadata for every Likert battery defined in experience_reflection."""
  from examples.concordia_island.sim import experience_reflection as er  # pylint: disable=g-import-not-at-top

  tasks = [
      er.esm_affect_task(),
      er.bfi10_task(),
      er.bfi2_task(),
      er.mems_nightly_task(),
      er.swls_task(),
  ]
  tasks.extend(er.ai_survey_tasks())
  specs: ItemSpecs = {}
  for task in tasks:
    if not isinstance(task, er.LikertBatteryTask):
      continue
    n_points = len(task.scale_labels)
    specs[task.name] = {
        item.statement: (item.dimension, item.reverse_scored, n_points)
        for item in task.items
    }
  return specs


def cronbach_alpha(rows: Sequence[Sequence[float]]) -> float:
  """Computes Cronbach's alpha for an (n_obs, n_items) numeric table."""
  if len(rows) < 2 or len(rows[0]) < 2:
    return float('nan')
  k = len(rows[0])
  item_vars = [statistics.variance(row[j] for row in rows) for j in range(k)]
  total_var = statistics.variance(sum(row) for row in rows)
  if total_var <= 0:
    return float('nan')
  return float((k / (k - 1.0)) * (1.0 - sum(item_vars) / total_var))


def icc_one_way(groups: Sequence[Sequence[float]]) -> float:
  """Computes one-way random-effects ICC(1,1) across agent rating series."""
  valid = [[float(x) for x in g] for g in groups if len(g) >= 2]
  if len(valid) < 2:
    return float('nan')
  all_vals: list[float] = []
  for g in valid:
    all_vals.extend(g)
  grand_mean = statistics.mean(all_vals)
  n_total = len(all_vals)
  k_groups = len(valid)
  ss_between = sum(
      len(g) * (statistics.mean(g) - grand_mean) ** 2 for g in valid
  )
  ss_within = 0.0
  for g in valid:
    gm = statistics.mean(g)
    ss_within += sum((x - gm) ** 2 for x in g)
  ms_between = ss_between / (k_groups - 1)
  ms_within = ss_within / (n_total - k_groups)
  n_bar = (n_total - sum(len(g) ** 2 for g in valid) / n_total) / (
      k_groups - 1
  )
  denom = ms_between + (n_bar - 1.0) * ms_within
  if denom <= 0:
    return float('nan')
  return float((ms_between - ms_within) / denom)


def match_battery(
    observed_statements: set[str], specs: ItemSpecs
) -> dict[str, tuple[str, bool, int]]:
  """Returns the defined battery whose items best match the observed ones.

  Task names are not reliable for this: e.g. the paper runs log the 60-item
  BFI-2 under the task name 'bfi10'. Batteries are therefore matched on item
  statements, and a match must cover at least half of the observed items.

  Args:
    observed_statements: All item statements seen for one task.
    specs: Item metadata from `likert_item_specs`.

  Returns:
    `{statement: (dimension, reverse_scored, n_points)}`, or {} if no battery
    matches.
  """
  best: dict[str, tuple[str, bool, int]] = {}
  best_overlap = 0
  for items in specs.values():
    overlap = len(observed_statements & set(items))
    if overlap > best_overlap:
      best, best_overlap = items, overlap
  if not observed_statements or best_overlap * 2 < len(observed_statements):
    return {}
  return best


def subscale_alpha(
    observations: Sequence[Mapping[str, float]],
    items: Mapping[str, tuple[bool, int]],
) -> tuple[float, int]:
  """Cronbach's alpha for one subscale from statement-keyed item scores.

  Args:
    observations: One `{statement: displayed 1-based score}` dict per
      completed battery.
    items: `{statement: (reverse_scored, n_scale_points)}` for the subscale.

  Returns:
    (alpha, number of complete observations used).
  """
  statements = sorted(items)
  if len(statements) < 2:
    return float('nan'), 0
  rows = []
  for obs in observations:
    if not all(s in obs for s in statements):
      continue
    row = []
    for s in statements:
      reverse, n_points = items[s]
      score = float(obs[s])
      row.append((n_points + 1) - score if reverse else score)
    rows.append(row)
  return cronbach_alpha(rows), len(rows)


def summarize_run(
    run_dir: str,
    shock_tick: int = 40,
    item_specs: ItemSpecs | None = None,
) -> dict[str, Any]:
  """Computes per-subscale survey summaries for a run folder."""
  specs = likert_item_specs() if item_specs is None else item_specs
  run = run_loader.load_run(run_dir)

  by_dim_agent: dict[str, dict[str, list[tuple[int, float]]]] = (
      collections.defaultdict(lambda: collections.defaultdict(list))
  )
  item_obs: dict[str, list[dict[str, float]]] = collections.defaultdict(list)

  for agent, data in run.items():
    for entry in data['surveys']:
      if not isinstance(entry, dict):
        continue
      task = str(entry.get('task', ''))
      tick = int(entry.get('tick', 0))
      dim_scores = entry.get('dimension_scores')
      if not isinstance(dim_scores, dict):
        continue
      for dim, val in dim_scores.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
          by_dim_agent[f'{task}.{dim}'][agent].append((tick, float(val)))
      raw_items = entry.get('item_scores')
      if isinstance(raw_items, dict):
        item_obs[task].append({
            str(k): float(v)
            for k, v in raw_items.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        })

  battery_for_task = {}
  for task, rows in item_obs.items():
    observed: set[str] = set()
    for obs in rows:
      observed.update(obs)
    battery_for_task[task] = match_battery(observed, specs)

  summary: dict[str, Any] = {}
  for key, agents in sorted(by_dim_agent.items()):
    task, dim = key.split('.', 1)
    pre: list[float] = []
    post: list[float] = []
    series: list[list[float]] = []
    for pts in agents.values():
      series.append([v for _, v in pts])
      for t, v in pts:
        (pre if t < shock_tick else post).append(v)
    icc = icc_one_way(series)
    sub_items = {
        stmt: (rev, n_points)
        for stmt, (d, rev, n_points) in battery_for_task.get(task, {}).items()
        if d == dim
    }
    alpha, n_alpha = subscale_alpha(item_obs.get(task, []), sub_items)
    summary[key] = {
        'n_agents': len(agents),
        'n_items': len(sub_items),
        'pre_mean': round(statistics.mean(pre), 3) if pre else None,
        'post_mean': round(statistics.mean(post), 3) if post else None,
        'icc_1_1': None if math.isnan(icc) else round(icc, 3),
        'cronbach_alpha': None if math.isnan(alpha) else round(alpha, 3),
        'alpha_n_obs': n_alpha,
    }
  return summary


def main() -> None:
  """CLI entrypoint for psychometric summaries."""
  parser = argparse.ArgumentParser(
      description='Compute psychometric reliability and shock summaries.'
  )
  parser.add_argument('--run_dir', required=True, help='Path to run folder.')
  parser.add_argument(
      '--shock_tick',
      type=int,
      default=40,
      help='Tick boundary separating pre- and post-shock observations.',
  )
  args = parser.parse_args()
  print(json.dumps(summarize_run(args.run_dir, args.shock_tick), indent=2))


if __name__ == '__main__':
  main()
