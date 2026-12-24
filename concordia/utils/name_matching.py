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

"""Exact matching of entity names inside free text.

A name matches only as a whole: 'Bob' does not match inside 'Bobby'. Names may
start or end with punctuation ('Robert Smith Jr.'), so the boundaries are
"not next to a word character" rather than regex word boundaries, which never
match between a trailing '.' and a following space.
"""

from collections.abc import Iterable
import re


def _pattern(name: str) -> str:
  return rf'(?<!\w){re.escape(name)}(?!\w)'


def starts_with_name(text: str, name: str) -> bool:
  """Returns True if `text` starts with `name` and the name ends there."""
  return re.match(_pattern(name), text) is not None


def find_mentioned_name(text: str, names: Iterable[str]) -> str | None:
  """Returns the name mentioned in `text`, or None.

  When several names match, the longest one wins, so 'Ana Lopez' is preferred
  over 'Ana' for a text that mentions 'Ana Lopez'. Ties keep the order of
  `names`.

  Args:
    text: The text to search.
    names: The candidate names.
  """
  best = None
  for name in names:
    if not name or (best is not None and len(name) <= len(best)):
      continue
    if re.search(_pattern(name), text):
      best = name
  return best
