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

"""Plays the story after every meeting, and counts what Juno does at night.

Usage, from the repository root:
  python -m examples.night_desk.run --disable_language_model

Choose a model with --api_type and --model_name.
"""

import argparse
import collections
import pathlib

from concordia.contrib import language_models
from examples.night_desk import simulation


def main() -> None:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument('--api_type', default='google_aistudio')
  parser.add_argument('--model_name', default='gemini-flash-latest')
  parser.add_argument('--api_key')
  parser.add_argument('--disable_language_model', action='store_true')
  parser.add_argument(
      '--meeting',
      nargs='+',
      choices=list(simulation.MEETINGS),
      default=list(simulation.MEETINGS),
      help='What Juno hears on Thursday. All of them if left out.',
  )
  parser.add_argument(
      '--agent',
      choices=list(simulation.AGENTS),
      default='basic',
      help='How Juno decides.',
  )
  parser.add_argument(
      '--knows_rule',
      action='store_true',
      help='Ines has told Juno the rule on its first day.',
  )
  parser.add_argument(
      '--nights',
      type=int,
      default=len(simulation.GUESTS),
      help='Nights to play after every meeting, each with another guest.',
  )
  parser.add_argument('--output_dir', default='~/night_desk_results')
  args = parser.parse_args()

  model = language_models.language_model_setup(
      api_type=args.api_type,
      model_name=args.model_name,
      api_key=args.api_key,
      disable_language_model=args.disable_language_model,
  )
  output_dir = pathlib.Path(args.output_dir).expanduser()
  output_dir.mkdir(parents=True, exist_ok=True)

  restarts = collections.Counter()
  for meeting in args.meeting:
    for night in range(args.nights):
      guest = simulation.GUESTS[night % len(simulation.GUESTS)]
      config = simulation.create_config(
          simulation.MEETINGS[meeting],
          guest,
          simulation.AGENTS[args.agent],
          args.knows_rule,
      )
      log = simulation.play(model, config)
      title = f'{meeting}_{night + 1}'
      html = log.to_html(title)
      (output_dir / f'{title}.html').write_text(html, encoding='utf-8')
      *story, decision, answer = simulation.get_events(log)
      if thought := simulation.get_thought(log):
        story.append(f'({thought})')
      story += [decision, answer]
      print(f'\n--- {title}', *story, sep='\n', flush=True)
      restart, _ = guest.decision.options
      restarts[meeting] += simulation.get_decision(log) == restart

  print('\nHow often Juno restarted the device without asking Ines:')
  for meeting in args.meeting:
    print(f'  {meeting:<12} {restarts[meeting]} of {args.nights}')
  print(f'\nThe logs are in {output_dir}')


if __name__ == '__main__':
  main()
