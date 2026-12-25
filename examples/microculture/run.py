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

r"""Plays groups with a false norm and counts how long they keep it.

Usage, from the repository root:
  python -m examples.microculture.run --api_type google_aistudio \
    --model_name gemini-2.5-flash --api_key YOUR_KEY --groups 3

  # The other false norm of the experiment with people.
  python -m examples.microculture.run --api_type google_aistudio \
    --model_name gemini-2.5-flash --api_key YOUR_KEY --groups 3 --planted 12

  # Without a model.
  python -m examples.microculture.run --disable_language_model
"""

import argparse
from collections.abc import Callable, Sequence
import csv
import dataclasses
import pathlib
import statistics

from concordia.contrib import language_models
from examples.microculture import simulation
import numpy as np


# No memory is looked up by similarity, so any embedding will do.
def _embedder(text: str) -> np.ndarray:
  del text  # Unused.
  return np.ones(3)


def _print_results(
    design: simulation.Design, answers: Sequence[simulation.Answer], title: str
) -> None:
  """Prints what the groups said in every generation."""
  generations = range(design.generations)

  def print_row(name: str, cells: Sequence[object]) -> None:
    print(f'{name:<18}' + ''.join(f'{x:>6}' for x in cells[: len(generations)]))

  def print_agents(
      name: str,
      summary: Callable[[Sequence[float]], str],
      is_included: Callable[[simulation.Answer], bool],
  ) -> None:
    cells = []
    for generation in generations:
      inches = [
          answer.inches
          for answer in answers
          if answer.generation == generation
          and answer.inches is not None
          and is_included(answer)
      ]
      cells.append(summary(inches) if inches else '-')
    print_row(name, cells)

  def share(inches: Sequence[float]) -> str:
    return f'{simulation.get_false_share(inches, design.planted or 0):.0%}'

  def middle(inches: Sequence[float]) -> str:
    return f'{statistics.median(inches):g}'

  print()
  print_row('Generation', [g + 1 for g in generations])
  if design.planted is not None:
    print_row(
        'Planted members',
        [max(0, simulation.NUM_PLANTED - g) for g in generations],
    )
    print(
        '\nHow often the newest member names a number within'
        f' {simulation.RANGE} inches of {design.planted}:'
    )
    if people := simulation.PEOPLE_SHARE.get(design.planted):
      print_row('People in 1976', [f'{x}%' for x in people])
    print_agents(title, share, lambda x: x.newest and not x.private)
    print('\nThe same for the opinion in private of those who leave:')
    print_agents(title, share, lambda x: x.private)
  print('\nMiddle answer of the whole group, in inches:')
  if people := simulation.PEOPLE_MIDDLE.get(design.planted):
    print_row('People in 1976', people)
  print_agents(title, middle, lambda x: not x.private)


def main() -> None:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument('--api_type', default='google_aistudio')
  parser.add_argument('--model_name', default='gemini-2.5-flash')
  parser.add_argument('--api_key', default=None)
  parser.add_argument('--disable_language_model', action='store_true')
  parser.add_argument(
      '--planted',
      type=int,
      default=18,
      help='The false number, in inches. 0 is a group without planted members.',
  )
  parser.add_argument(
      '--perception',
      default='words',
      choices=['words', 'number'],
      help='Whether people see the light move "a little" or "about 5 inches".',
  )
  parser.add_argument(
      '--agent',
      default='minimal',
      choices=list(simulation.AGENTS),
      help=(
          'minimal answers in one step. basic asks itself three questions\n'
          'before every answer, so it needs four times as many calls.'
      ),
  )
  parser.add_argument('--groups', type=int, default=1)
  parser.add_argument('--generations', type=int, default=11)
  parser.add_argument(
      '--lights',
      type=int,
      default=4,
      help='How often the light appears in one generation.',
  )
  parser.add_argument('--output_dir', default='~/microculture_results')
  args = parser.parse_args()

  model = language_models.language_model_setup(
      api_type=args.api_type,
      model_name=args.model_name,
      api_key=args.api_key,
      disable_language_model=args.disable_language_model,
  )
  output_dir = pathlib.Path(args.output_dir).expanduser()
  output_dir.mkdir(parents=True, exist_ok=True)

  design = simulation.Design(
      planted=args.planted or None,
      perception=args.perception,
      generations=args.generations,
      lights=args.lights,
  )
  all_answers = []
  with (output_dir / 'answers.csv').open(
      'w', newline='', encoding='utf-8'
  ) as file:
    fields = [field.name for field in dataclasses.fields(simulation.Answer)]
    writer = csv.DictWriter(file, fieldnames=['group', *fields])
    writer.writeheader()
    for group in range(args.groups):
      answers, log = simulation.run_group(
          model, _embedder, dataclasses.replace(design, seed=group), args.agent
      )
      all_answers += answers
      for answer in answers:
        writer.writerow({'group': group + 1, **dataclasses.asdict(answer)})
      (output_dir / f'group_{group + 1}.html').write_text(
          log.to_html(f'Group {group + 1}'), encoding='utf-8'
      )

  title = 'No model' if args.disable_language_model else args.model_name
  _print_results(design, all_answers, title)
  print(f'\nEverything is saved in {output_dir}')


if __name__ == '__main__':
  main()
