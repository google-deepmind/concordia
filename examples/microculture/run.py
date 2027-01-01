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

r"""Plays groups with an arbitrary norm, and shows what stays of it.

Usage, from the repository root:
  # Without a language model.
  python -m examples.microculture.run --disable_language_model

  # As in 1976: nobody reacts to what somebody says.
  python -m examples.microculture.run --api_type=YOUR_API \
    --model_name=YOUR_MODEL

  # With sanctions: planted members object to other numbers. From generation 3
  # on, the first number of everybody new is much too high.
  python -m examples.microculture.run --api_type=YOUR_API \
    --model_name=YOUR_MODEL --reaction=objection --rule_breakers=3
"""

import argparse
from collections.abc import Sequence
import dataclasses
import functools
import pathlib

from concordia.contrib import language_models
from examples.microculture import simulation
import numpy as np
import pandas as pd

# What MacNeil and Sherif (1976, Table 3) saw in every generation, for a norm of
# 12 and one of 18 inches: how often the newest member was within 3 inches of
# it, and the middle answer of the group.
_PEOPLE = {
    12: {
        'near': (0.99, 0.9, 0.95, 0.93, 0.82, 0.6, 0.7, 0.4, 0.29, 0.38, 0.25),
        'middle': (11.7, 12, 12, 11.2, 10.5, 10.2, 9.5, 10, 8.2, 8.1, 7.5),
    },
    18: {
        'near': (0.95, 0.91, 0.69, 0.55, 0.23, 0.15, 0.05, 0.01, 0, 0, 0),
        'middle': (17, 17.5, 16.5, 16.5, 12.5, 10.5, 7.7, 7.5, 6.5, 7, 6),
    },
}
# From this generation on, nobody in the room has ever met a planted member.
_LATE = 2 * simulation.NUM_PLANTED + 1


# No memory is looked up by similarity, so any embedding will do.
def _embedder(text: str) -> np.ndarray:
  del text  # Unused.
  return np.ones(3)


def _print_light(
    design: simulation.Design, answers: Sequence[simulation.Answer]
) -> None:
  """Prints what everybody said about one light, in the order of speaking."""
  first = answers[0]
  group = design.get_group(first.generation)
  if (first.light - 1) % design.lights == 0:
    roles = dict.fromkeys(design.planted_names, ' (planted)')
    breaks_rule = first.generation in design.rule_breakers
    roles[group[-1]] = ' (new, breaks the rule)' if breaks_rule else ' (new)'
    people = ', '.join(name + roles.get(name, '') for name in group)
    print(f'\nGeneration {first.generation}: {people}')
  numbers = [
      f'{x.name} {"-" if x.inches is None else f"{x.inches:g}"}'
      for x in answers
  ]
  start = f'  Light {first.light}: '
  if first.reaction:
    remark = simulation.REACTIONS[first.reaction]
    remark = remark.format(old=group[0], new=first.name)
    print(f'{start}{numbers.pop(0)}. {remark}.')
    start = ' ' * len(start)
  print(start + ', '.join(numbers), flush=True)


def summarize(
    design: simulation.Design, answers: pd.DataFrame, choices: pd.DataFrame
) -> pd.DataFrame:
  """Returns a table with one column for every generation."""
  # The numbers that the study has set do not count.
  said = answers[~answers.rule_breaker].dropna(subset=['inches'])
  said = said.set_index('generation')
  is_near = (said.inches - design.planted).abs() <= simulation.RANGE
  near = is_near[said.newest].groupby(level=0).mean()
  middle = said.inches.groupby(level=0).median()
  # Reactions were not part of the experiment of 1976.
  people = None if design.reaction else _PEOPLE.get(design.planted)
  rows = []
  if design.planted:
    rows.append((f'newest near {design.planted}', near, '{:.0%}'))
  if people:
    near = pd.Series(people['near'], range(1, 12))
    rows.append(('  people in 1976', near, '{:.0%}'))
  rows.append(('middle answer', middle, '{:g}'))
  if people:
    middle = pd.Series(people['middle'], range(1, 12))
    rows.append(('  people in 1976', middle, '{:g}'))
  if len(choices):
    asked = choices[choices.remembers_reactions].set_index('generation')
    objects = asked.chosen == 'objection'
    for about in ('too high', 'own'):
      share = objects[asked.about == about].groupby(level=0).mean()
      rows.append((f'object if {about}', share, '{:.0%}'))
  labels, values, forms = zip(*rows)
  return pd.DataFrame(
      [x.map(form.format) for x, form in zip(values, forms, strict=True)],
      index=labels,
      columns=pd.RangeIndex(1, design.generations + 1, name='generation'),
  ).fillna('-')


def _compare_memories(choices: pd.DataFrame) -> str:
  """Compares the same people with and without the reactions in their memory."""
  asked = choices[choices.about == 'too high']
  forgot = asked[~asked.remembers_reactions][['group', 'generation']]
  asked = asked.merge(forgot.drop_duplicates())
  objects = asked.chosen == 'objection'
  share = objects.groupby(asked.remembers_reactions).mean()
  return (
      f'From generation {_LATE} on, people who remember a reaction object to'
      f' much too high numbers in {share[True]:.0%} of the cases.\nWithout the'
      f' reactions in their memory, it is {share[False]:.0%}.'
  )


def main() -> None:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument('--api_type', default='google_aistudio')
  parser.add_argument('--model_name', default='gemini-flash-latest')
  parser.add_argument('--api_key')
  parser.add_argument('--disable_language_model', action='store_true')
  parser.add_argument('--output_dir', default='~/microculture_results')
  parser.add_argument(
      '--agent',
      choices=list(simulation.AGENTS),
      default='minimal',
      help='Who takes part, next to the planted members.',
  )
  parser.add_argument('--groups', type=int, default=1)
  parser.add_argument('--generations', type=int, default=11)
  parser.add_argument(
      '--lights',
      type=int,
      default=4,
      help='How often the light appears in one generation.',
  )
  parser.add_argument(
      '--planted',
      type=int,
      default=18,
      help='The norm, in inches. 0 is a group without planted members.',
  )
  parser.add_argument(
      '--reaction',
      choices=list(simulation.REACTIONS),
      help='What planted members do when somebody new names another number.',
  )
  parser.add_argument(
      '--rule_breakers',
      type=int,
      metavar='GENERATION',
      help='From here on, the first number of everybody new is much too high.',
  )
  args = parser.parse_args()

  model = language_models.language_model_setup(
      api_type=args.api_type,
      model_name=args.model_name,
      api_key=args.api_key,
      disable_language_model=args.disable_language_model,
  )
  output_dir = pathlib.Path(args.output_dir).expanduser()
  output_dir.mkdir(parents=True, exist_ok=True)

  end = args.generations + 1
  answers, choices = [], []
  for group in range(1, args.groups + 1):
    design = simulation.Design(
        planted=args.planted,
        generations=args.generations,
        lights=args.lights,
        seed=group - 1,
        reaction=args.reaction,
        rule_breakers=range(args.rule_breakers or end, end),
    )
    if args.groups > 1:
      print(f'\n--- Group {group}')
    study, log = simulation.run_group(
        model,
        _embedder,
        design,
        simulation.AGENTS[args.agent],
        functools.partial(_print_light, design),
    )
    for table, items in ((answers, study.answers), (choices, study.choices)):
      table += [{'group': group, **dataclasses.asdict(x)} for x in items]
    pd.DataFrame(answers).to_csv(output_dir / 'answers.csv', index=False)
    pd.DataFrame(choices).to_csv(output_dir / 'choices.csv', index=False)
    (output_dir / f'group_{group}.html').write_text(
        log.to_html(f'Group {group}'), encoding='utf-8'
    )

  answers, choices = pd.DataFrame(answers), pd.DataFrame(choices)
  print(f'\n{summarize(design, answers, choices).to_string()}')
  late = choices[choices.generation >= _LATE] if len(choices) else choices
  if len(late) and not late.remembers_reactions.all():
    print(f'\n{_compare_memories(late)}')
  print(f'\nEverything is saved in {output_dir}')


if __name__ == '__main__':
  main()
