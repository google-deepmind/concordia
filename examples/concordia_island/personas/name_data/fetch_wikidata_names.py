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

r"""Fetches given/family name frequencies from Wikidata into JSON snapshots.

Wikidata content is CC0 1.0 (https://www.wikidata.org/wiki/Wikidata:Licensing).
For each population (humans, Q5, selected by place of birth or citizenship) we
count, per English label:

  - given names (P735) by the person's sex (P21: female Q6581072,
    male Q6581097), as the number of distinct people carrying the name;
  - family names (P734), as the number of distinct people.

We also store the English labels of the people themselves that could be
produced by combining a stored given and family name, so that
`personas/wikidata_names.py` can refuse to hand out a real person's full name.

Labels that look like QIDs, contain digits or variant separators ('/', ',',
brackets), are bare initials ('K.') or are one character long are skipped
(see `is_usable_label`). Any HTTP or parse error stops the script; nothing is
written unless every query succeeds.

Snapshots written (next to this file):
  kerala_wikidata.json  -- born in Kerala (Q1186), P19/P131*.
  lagos_wikidata.json   -- born in Lagos State (Q815913), P19/P131*, plus a
                           separate pool of Nigerian citizens (P27 = Q1033).

Usage:
  python -m examples.concordia_island.personas.name_data.fetch_wikidata_names
"""

from collections.abc import Mapping, Sequence
import datetime
import json
import os
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from absl import app
from absl import flags
from absl import logging

_ENDPOINT = 'https://query.wikidata.org/sparql'
_USER_AGENT = (
    'ConcordiaIslandNameFetcher/1.0'
    ' (https://github.com/google-deepmind/concordia; lcross@google.com)'
)
_SOURCE = 'Wikidata (CC0 1.0)'
_LICENSE_URL = 'https://www.wikidata.org/wiki/Wikidata:Licensing'

_FEMALE = 'Q6581072'
_MALE = 'Q6581097'
_SEX_KEYS = {_FEMALE: 'female', _MALE: 'male'}

_HERE = os.path.dirname(os.path.abspath(__file__))

# Graph pattern selecting the people of each pool; binds ?p.
POOLS: Mapping[str, Mapping[str, str]] = {
    'kerala_born': {
        'description': 'Humans whose place of birth is located in Kerala.',
        'pattern': (
            '?p wdt:P31 wd:Q5 ; wdt:P19 ?pob . ?pob wdt:P131* wd:Q1186 .'
        ),
    },
    'lagos_born': {
        'description': 'Humans whose place of birth is located in Lagos State.',
        'pattern': (
            '?p wdt:P31 wd:Q5 ; wdt:P19 ?pob . ?pob wdt:P131* wd:Q815913 .'
        ),
    },
    'nigeria_citizens': {
        'description': 'Humans with Nigerian citizenship (P27 = Q1033).',
        'pattern': '?p wdt:P31 wd:Q5 ; wdt:P27 wd:Q1033 .',
    },
}

# Output file -> pools it contains (first pool is the primary one).
SNAPSHOTS: Mapping[str, Sequence[str]] = {
    'kerala_wikidata.json': ('kerala_born',),
    'lagos_wikidata.json': ('lagos_born', 'nigeria_citizens'),
}

_QUERY_GIVEN = """SELECT ?name ?sex (COUNT(DISTINCT ?p) AS ?n) WHERE {{
  {pattern}
  ?p wdt:P735 ?g ; wdt:P21 ?sex .
  VALUES ?sex {{ wd:%s wd:%s }}
  ?g rdfs:label ?name . FILTER(LANG(?name) = "en")
}} GROUP BY ?name ?sex""" % (_FEMALE, _MALE)

_QUERY_GIVEN_PEOPLE = """SELECT ?sex (COUNT(DISTINCT ?p) AS ?n) WHERE {{
  {pattern}
  ?p wdt:P735 ?g ; wdt:P21 ?sex .
  VALUES ?sex {{ wd:%s wd:%s }}
}} GROUP BY ?sex""" % (_FEMALE, _MALE)

_QUERY_FAMILY = """SELECT ?name (COUNT(DISTINCT ?p) AS ?n) WHERE {{
  {pattern}
  ?p wdt:P734 ?f .
  ?f rdfs:label ?name . FILTER(LANG(?name) = "en")
}} GROUP BY ?name"""

_QUERY_FAMILY_PEOPLE = """SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE {{
  {pattern}
  ?p wdt:P734 ?f .
}}"""

_QUERY_PEOPLE_LABELS = """SELECT DISTINCT ?label WHERE {{
  {pattern}
  ?p rdfs:label ?label . FILTER(LANG(?label) = "en")
}}"""

_QID_RE = re.compile(r'^Q\d+$')
_DIGIT_RE = re.compile(r'\d')
# Bare initials such as 'K.' or 'K. P.' (P735 items for Kerala house-name
# initials); not usable as a persona's given or family name.
_INITIALS_RE = re.compile(r'^(?:\w\.\s*)+$')
# Labels listing variants or qualifiers, e.g. 'Fəzl / Fadhl / Fadl'.
_SEPARATOR_RE = re.compile(r'[/()\[\],;]')

_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir', _HERE, 'Directory to write the snapshot JSON files to.'
)
_TIMEOUT = flags.DEFINE_integer(
    'timeout_s', 120, 'HTTP timeout per SPARQL query, seconds.'
)
_RETRIES = flags.DEFINE_integer(
    'retries', 3, 'Attempts per query on HTTP 429/5xx before failing.'
)


def run_query(query: str) -> list[dict[str, Any]]:
  """Runs a SPARQL query; returns the bindings. Raises on any failure."""
  url = _ENDPOINT + '?' + urllib.parse.urlencode({'query': query})
  request = urllib.request.Request(
      url,
      headers={
          'Accept': 'application/sparql-results+json',
          'User-Agent': _USER_AGENT,
      },
  )
  last_error = None
  for attempt in range(1, _RETRIES.value + 1):
    try:
      with urllib.request.urlopen(request, timeout=_TIMEOUT.value) as resp:
        payload = json.load(resp)
      return payload['results']['bindings']
    except urllib.error.HTTPError as e:
      last_error = e
      if e.code not in (429, 500, 502, 503, 504) or attempt == _RETRIES.value:
        body = e.read()[:500].decode('utf-8', 'replace')
        raise RuntimeError(
            f'Wikidata query failed: HTTP {e.code} {e.reason}: {body}\n'
            f'Query:\n{query}'
        ) from e
      wait = int(e.headers.get('Retry-After', '0') or 0) or 10 * attempt
      logging.warning(
          'HTTP %d on attempt %d/%d; retrying in %ds',
          e.code, attempt, _RETRIES.value, wait,
      )
      time.sleep(wait)
  raise RuntimeError(f'Wikidata query failed: {last_error}\nQuery:\n{query}')


def is_usable_label(label: str) -> bool:
  """False for empty, QID-like, digit-bearing or initials-only labels."""
  label = label.strip()
  return (
      bool(label)
      and not _QID_RE.match(label)
      and not _DIGIT_RE.search(label)
      and not _INITIALS_RE.match(label)
      and not _SEPARATOR_RE.search(label)
      and len(label) > 1
  )


def _qid(uri: str) -> str:
  return uri.rsplit('/', 1)[-1]


def fetch_pool(pool: str, retrieved_at: str) -> tuple[dict[str, Any], set[str]]:
  """Fetches one pool; returns (pool JSON, English labels of its people)."""
  pattern = POOLS[pool]['pattern']
  queries = {
      'given_names': _QUERY_GIVEN.format(pattern=pattern),
      'given_name_people': _QUERY_GIVEN_PEOPLE.format(pattern=pattern),
      'family_names': _QUERY_FAMILY.format(pattern=pattern),
      'family_name_people': _QUERY_FAMILY_PEOPLE.format(pattern=pattern),
      'people_labels': _QUERY_PEOPLE_LABELS.format(pattern=pattern),
  }
  results = {}
  for key, query in queries.items():
    logging.info('%s: running %s query', pool, key)
    results[key] = run_query(query)
    logging.info('%s: %s -> %d rows', pool, key, len(results[key]))

  given: dict[str, dict[str, int]] = {'female': {}, 'male': {}}
  skipped_given = 0
  for row in results['given_names']:
    name = row['name']['value'].strip()
    if not is_usable_label(name):
      skipped_given += 1
      continue
    sex = _SEX_KEYS[_qid(row['sex']['value'])]
    given[sex][name] = given[sex].get(name, 0) + int(row['n']['value'])

  family: dict[str, int] = {}
  skipped_family = 0
  for row in results['family_names']:
    name = row['name']['value'].strip()
    if not is_usable_label(name):
      skipped_family += 1
      continue
    family[name] = family.get(name, 0) + int(row['n']['value'])

  people_with_given = {
      _SEX_KEYS[_qid(row['sex']['value'])]: int(row['n']['value'])
      for row in results['given_name_people']
  }
  people_with_family = int(results['family_name_people'][0]['n']['value'])
  labels = {row['label']['value'].strip() for row in results['people_labels']}

  for sex in ('female', 'male'):
    if not given[sex]:
      raise RuntimeError(f'{pool}: no {sex} given names returned.')
  if not family:
    raise RuntimeError(f'{pool}: no family names returned.')

  pool_json = {
      'description': POOLS[pool]['description'],
      'retrieved_at': retrieved_at,
      'queries': dict(queries),
      'counts': {
          'people_with_given_name': {
              'female': people_with_given.get('female', 0),
              'male': people_with_given.get('male', 0),
          },
          'distinct_given_names': {
              'female': len(given['female']),
              'male': len(given['male']),
          },
          'people_with_family_name': people_with_family,
          'distinct_family_names': len(family),
          'people_with_english_label': len(labels),
          'skipped_given_name_labels': skipped_given,
          'skipped_family_name_labels': skipped_family,
      },
      'given_names': {
          sex: dict(sorted(names.items(), key=lambda kv: (-kv[1], kv[0])))
          for sex, names in given.items()
      },
      'family_names': dict(
          sorted(family.items(), key=lambda kv: (-kv[1], kv[0]))
      ),
  }
  return pool_json, labels


def collidable_full_names(
    labels: set[str],
    given_names: set[str],
    family_names: set[str],
) -> list[str]:
  """Labels equal (case-insensitively) to some '<given> <family>' combo."""
  givens = {g.casefold() for g in given_names}
  families = {f.casefold() for f in family_names}
  out = set()
  for label in labels:
    cf = label.casefold()
    for i, ch in enumerate(cf):
      if ch == ' ' and cf[:i] in givens and cf[i + 1:] in families:
        out.add(label)
        break
  return sorted(out)


def build_snapshot(pools: Sequence[str]) -> dict[str, Any]:
  """Fetches the requested Wikidata name pools and assembles a snapshot dict."""
  retrieved_at = datetime.datetime.now(datetime.timezone.utc).isoformat(
      timespec='seconds'
  )
  pool_json = {}
  all_labels: set[str] = set()
  for pool in pools:
    pool_json[pool], labels = fetch_pool(pool, retrieved_at)
    all_labels |= labels
  given_names = set()
  family_names = set()
  for p in pool_json.values():
    for names in p['given_names'].values():
      given_names |= set(names)
    family_names |= set(p['family_names'])
  real = collidable_full_names(all_labels, given_names, family_names)
  return {
      'metadata': {
          'source': _SOURCE,
          'license_url': _LICENSE_URL,
          'endpoint': _ENDPOINT,
          'retrieved_at': retrieved_at,
          'generated_by': (
              'examples/concordia_island/personas/name_data/'
              'fetch_wikidata_names.py'
          ),
          'pools': list(pools),
          'label_filter': (
              'English rdfs:label; labels matching ^Q\\d+$, containing'
              ' digits or any of / ( ) [ ] , ;, made only of initials (e.g.'
              ' "K." or "K. P.") or one character long are skipped.'
          ),
          'real_full_names_note': (
              'English labels of people in any pool that equal (ignoring'
              ' case) "<given> <family>" for some stored given and family'
              ' name; samplers must not emit these.'
          ),
          'people_labels_total': len(all_labels),
          'real_full_names_count': len(real),
      },
      'pools': pool_json,
      'real_full_names': real,
  }


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  snapshots = {
      filename: build_snapshot(pools) for filename, pools in SNAPSHOTS.items()
  }
  # Write only after every query has succeeded.
  for filename, snapshot in snapshots.items():
    path = os.path.join(_OUTPUT_DIR.value, filename)
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(snapshot, f, ensure_ascii=False, indent=1)
      f.write('\n')
    logging.info(
        'Wrote %s (%d bytes): %s',
        path,
        os.path.getsize(path),
        {p: s['counts'] for p, s in snapshot['pools'].items()},
    )


if __name__ == '__main__':
  app.run(main)
