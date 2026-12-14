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
"""Loads Concordia Island run folders into a common per-agent structure.

Two on-disk layouts are supported:

1. Bundled paper runs (`data/paper_runs/<scenario>/<run>/`): one
   `<agent>_memories.json` file per resident, each with `memories` (list of
   strings) and `surveys` (list of measurement results).
2. Local runs written by `run.py --output_dir=...`: `entity_memories.json`
   (`{agent: [memory strings]}`) and `experience_data.json`
   (`{agent: [measurement results]}`).

Both are returned as `{agent: {'memories': [...], 'surveys': [...]}}`.
"""

import json
import os
from typing import Any

RunData = dict[str, dict[str, list[Any]]]


def _load_paper_run(run_dir: str, files: list[str]) -> RunData:
  """Loads per-agent `<agent>_memories.json` files (paper-run layout)."""
  out: RunData = {}
  for fn in files:
    with open(os.path.join(run_dir, fn), encoding='utf-8') as f:
      data = json.load(f)
    agent = (
        data.get('agent')
        or data.get('agent_name')
        or fn[: -len('_memories.json')]
    )
    out[agent] = {
        'memories': list(data.get('memories', [])),
        'surveys': list(data.get('surveys', [])),
    }
  return out


def _load_local_run(run_dir: str) -> RunData:
  """Loads `entity_memories.json` + `experience_data.json` (run.py layout)."""
  out: RunData = {}
  mem_path = os.path.join(run_dir, 'entity_memories.json')
  exp_path = os.path.join(run_dir, 'experience_data.json')
  if os.path.exists(mem_path):
    with open(mem_path, encoding='utf-8') as f:
      for agent, mems in json.load(f).items():
        out.setdefault(agent, {'memories': [], 'surveys': []})
        out[agent]['memories'] = list(mems or [])
  if os.path.exists(exp_path):
    with open(exp_path, encoding='utf-8') as f:
      for agent, results in json.load(f).items():
        out.setdefault(agent, {'memories': [], 'surveys': []})
        out[agent]['surveys'] = list(results or [])
  return out


def load_run(run_dir: str) -> RunData:
  """Loads a paper-run or `run.py` output folder.

  Args:
    run_dir: Path to the run folder.

  Returns:
    `{agent: {'memories': [...], 'surveys': [...]}}`.

  Raises:
    FileNotFoundError: If `run_dir` holds neither layout.
  """
  if not os.path.isdir(run_dir):
    raise FileNotFoundError(f'Run directory not found: {run_dir}')
  paper_files = sorted(
      fn
      for fn in os.listdir(run_dir)
      if fn.endswith('_memories.json') and fn != 'entity_memories.json'
  )
  if paper_files:
    return _load_paper_run(run_dir, paper_files)
  data = _load_local_run(run_dir)
  if not data:
    raise FileNotFoundError(
        f'{run_dir} has no *_memories.json files and no entity_memories.json'
        ' or experience_data.json (expected a data/paper_runs/ folder or a'
        ' run.py --output_dir folder).'
    )
  return data
