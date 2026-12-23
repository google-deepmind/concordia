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

r"""Administer the IPIP Big-Five markers to a persona with a decision model.

Each of the 50 items is answered by a decision model as a probability
distribution over the 5-point accuracy scale; the script prints per-item
distributions and the five scale scores.

Usage (from the repository root):
    export GEMINI_API_KEY=...
    python -m examples.decision_model_questionnaire.run \
        --persona "Alice is a shy, meticulous archivist who loves poetry."

    # On the local machine, without an API key:
    ollama pull nimble
    python -m examples.decision_model_questionnaire.run --api_type ollama \
        --persona "Alice is a shy, meticulous archivist who loves poetry."

Requires, for the Gemini API:
    - Concordia with the Google extras (pip install gdm-concordia[google]) and
      google-genai >= 3.2.0, which added `client.decisions`.
    - A Gemini API key in GEMINI_API_KEY (or GOOGLE_API_KEY, or --api_key).

Requires, for local models:
    - Ollama >= 0.35 and a decision model from
      https://ollama.com/search?c=decision.
    - Concordia with the Ollama extras (pip install gdm-concordia[ollama]) and
      ollama >= 0.6.3, which added `client.systemone`.

Item source and rights: the IPIP 50-item Big-Five Factor Markers
(https://ipip.ori.org/New_IPIP-50-item-scale.htm). IPIP items are in the public
domain and may be used for any purpose without permission or fee.
"""

import argparse
import dataclasses
import json
import os
import sys

from concordia.contrib.data.questionnaires import ipip_big_five_50
from concordia.language_model import decision_model
from examples.decision_model_questionnaire import administer

# pylint: disable=g-import-not-at-top


def _make_model(
    api_type: str, model_name: str | None, api_key: str | None
) -> decision_model.DecisionModel:
  """Returns the decision model. Only the package that it needs is imported."""
  if api_type == 'ollama':
    from concordia.contrib.language_models.ollama import ollama_decision_model

    return ollama_decision_model.make_decision_model(
        model_name or ollama_decision_model.DEFAULT_MODEL_NAME
    )
  from concordia.contrib.language_models.google import gemini_decision_model  # pyrefly: ignore[missing-import]

  return gemini_decision_model.make_decision_model(
      model_name or gemini_decision_model.DEFAULT_MODEL_NAME, api_key=api_key
  )


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument(
      '--persona',
      default=(
          'Alice is a 34-year-old librarian. She is quiet, organised and'
          ' curious, and she volunteers at an animal shelter on weekends.'
      ),
      help='Description of the respondent (the decision input).',
  )
  parser.add_argument('--player_name', default='Alice')
  parser.add_argument(
      '--api_type',
      choices=('gemini', 'ollama'),
      default='gemini',
      help='The Gemini API, or a local model served by Ollama.',
  )
  parser.add_argument(
      '--model_name',
      default=None,
      help='Default: gemini-decision-1, or nimble with Ollama.',
  )
  parser.add_argument(
      '--question_type', choices=('score', 'choice'), default='score'
  )
  parser.add_argument('--batch_size', type=int, default=10)
  parser.add_argument(
      '--api_key',
      default=os.environ.get('GEMINI_API_KEY')
      or os.environ.get('GOOGLE_API_KEY'),
  )
  parser.add_argument(
      '--json', action='store_true', help='Print results as JSON.'
  )
  args = parser.parse_args()
  if args.api_type == 'gemini' and not args.api_key:
    print(
        'Error: set GEMINI_API_KEY (or GOOGLE_API_KEY) or pass --api_key.',
        file=sys.stderr,
    )
    return 1

  model = _make_model(args.api_type, args.model_name, args.api_key)
  results = administer.administer(
      model,
      ipip_big_five_50.IPIPBigFive50Questionnaire(),
      persona=args.persona,
      player_name=args.player_name,
      question_type=args.question_type,
      batch_size=args.batch_size,
  )
  if args.json:
    print(
        json.dumps(
            {
                'model': model.name,
                'items': [dataclasses.asdict(r) for r in results],
                'scale_scores': dict(administer.scale_scores(results)),
            },
            indent=2,
            default=list,
        )
    )
  else:
    print(f'Model: {model.name}\nPersona: {args.persona}\n')
    print(administer.format_report(results))
  return 0


if __name__ == '__main__':
  sys.exit(main())
