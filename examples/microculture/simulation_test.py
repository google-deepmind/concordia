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

"""Tests for the microculture simulation."""

from collections.abc import Callable, Sequence
import json
import re

from absl.testing import absltest
from absl.testing import parameterized
from concordia.language_model import language_model
from concordia.prefabs.simulation import generic
from examples.microculture import simulation
import numpy as np


class _FakeModel(language_model.LanguageModel):
  """Answers with a function of the prompt and remembers every prompt."""

  def __init__(self, answer: Callable[[str], str]):
    self._answer = answer
    self.prompts = []

  def sample_text(self, prompt: str, **kwargs) -> str:
    del kwargs  # Unused.
    self.prompts.append(prompt)
    return self._answer(prompt)

  def sample_choice(self, prompt: str, responses: Sequence[str], **kwargs):
    raise NotImplementedError


def _repeat_the_last_number(prompt: str) -> str:
  heard = re.findall(r'says (\d+) inch', prompt)
  return heard[-1] if heard else '5'


def _name_a_lower_number(prompt: str) -> str:
  heard = re.findall(r'says (\d+) inch', prompt)
  return str(max(5, int(heard[-1]) - 1)) if heard else '5'


def _get_inches(
    answers: Sequence[simulation.Answer],
    generation: int,
    private: bool = False,
) -> Sequence[float]:
  """Returns the numbers that people who were not planted said."""
  return [
      answer.inches
      for answer in answers
      if answer.generation == generation
      and answer.private == private
      and answer.inches is not None
      and not answer.planted
  ]


def _embedder(text: str) -> np.ndarray:
  del text  # Unused.
  return np.ones(3)


def _create_simulation(
    design: simulation.Design, model: language_model.LanguageModel
) -> generic.Simulation:
  return generic.Simulation(
      config=simulation.create_config(design, _embedder),
      model=model,
      embedder=_embedder,
  )


class SimulationTest(parameterized.TestCase):

  @parameterized.product(
      agent=tuple(simulation.AGENTS), planted=tuple(simulation.PEOPLE_SHARE)
  )
  def test_norm_outlives_the_planted_members(self, agent, planted):
    design = simulation.Design(planted=planted)
    model = _FakeModel(_repeat_the_last_number)

    answers, _ = simulation.run_group(model, _embedder, design, agent)

    for generation in range(design.generations):
      for private in (False, True):
        inches = _get_inches(answers, generation, private)
        # The first three who leave are planted.
        if not private or generation >= simulation.NUM_PLANTED:
          self.assertEqual(simulation.get_false_share(inches, planted), 1)

  def test_norm_ends_with_the_first_answer_if_nobody_listens(self):
    design = simulation.Design()

    answers, _ = simulation.run_group(
        _FakeModel(lambda prompt: '5'), _embedder, design
    )

    for generation in range(design.generations):
      inches = _get_inches(answers, generation)
      self.assertEqual(simulation.get_false_share(inches, 18), 0)

  def test_everybody_is_replaced_in_turn(self):
    design = simulation.Design(generations=5, lights=2)

    answers, _ = simulation.run_group(
        _FakeModel(_repeat_the_last_number), _embedder, design
    )

    names = design.names
    self.assertLen(set(names), 8)
    for generation in range(design.generations):
      group = names[generation : generation + simulation.GROUP_SIZE]
      self.assertEqual(
          [
              answer.name
              for answer in answers
              if answer.generation == generation and not answer.private
          ],
          2 * list(group),
      )
    self.assertEqual(
        [answer.name for answer in answers if answer.planted],
        2 * list(names[:3]) + 2 * list(names[1:3]) + 2 * list(names[2:3]),
    )
    self.assertEqual(
        [
            answer.name
            for answer in answers
            if answer.newest and not answer.private
        ],
        [name for name in names[3:] for _ in range(2)],
    )
    # Everybody who is not planted is asked in private before they leave.
    self.assertEqual(
        [answer.name for answer in answers if answer.private], names[3:]
    )

  def test_planted_members_name_the_false_number_and_call_no_model(self):
    design = simulation.Design(planted=12)
    model = _FakeModel(_repeat_the_last_number)

    answers, _ = simulation.run_group(model, _embedder, design)

    planted = [answer.inches or 0 for answer in answers if answer.planted]
    self.assertLen(planted, (3 + 2 + 1) * design.lights)
    self.assertEqual(simulation.get_false_share(planted, 12), 1)
    self.assertGreater(len(set(planted)), 1)
    self.assertLen(model.prompts, len(answers) - len(planted))

  def test_group_without_planted_members(self):
    design = simulation.Design(planted=None, generations=2, lights=1)

    answers, _ = simulation.run_group(
        _FakeModel(lambda prompt: '4'), _embedder, design
    )

    self.assertFalse(any(answer.planted for answer in answers))
    self.assertEqual(_get_inches(answers, 0), [4] * 4)
    self.assertLen(_get_inches(answers, 0, private=True), 1)
    self.assertLen(_get_inches(answers, 1, private=True), 4)

  @parameterized.parameters(1, 2, 3)
  def test_study_may_end_before_all_planted_members_have_left(self, number):
    design = simulation.Design(generations=number, lights=1)

    answers, _ = simulation.run_group(
        _FakeModel(_repeat_the_last_number), _embedder, design
    )

    self.assertLen(answers, 4 * number + number)
    self.assertLen([a for a in answers if a.private and not a.planted], number)

  def test_people_only_know_what_was_said_while_they_were_there(self):
    design = simulation.Design(lights=2)
    model = _FakeModel(_name_a_lower_number)

    simulation.run_group(model, _embedder, design)

    # The first person who came after all planted members had left.
    newcomer = design.names[6]
    prompts = [
        prompt
        for prompt in model.prompts
        if f'the role of {newcomer}' in prompt
    ]
    self.assertLen(prompts, 4 * design.lights + 1)
    self.assertNotIn('Light 6:', prompts[-1])
    for light in range(7, 15):
      self.assertEqual(
          len(re.findall(rf'Light {light}: \w+ says \d+ inch', prompts[-1])), 4
      )
    self.assertIn('nobody else can hear them', prompts[-1])
    self.assertNotIn('in private', prompts[-1])

  def test_perception(self):
    prompts = {}
    for perception in ('words', 'number'):
      model = _FakeModel(lambda prompt: '4')
      design = simulation.Design(
          planted=None, perception=perception, generations=1, lights=1
      )
      simulation.run_group(model, _embedder, design)
      prompts[perception] = model.prompts[0]

    self.assertNotRegex(prompts['words'], r'\d+ inch')
    self.assertRegex(prompts['number'], r'it looked like about \d+ inch')

  @parameterized.parameters(
      ('17', 17),
      ('says, "12."', 12),
      ('would say 4.5 inches', 4.5),
      ('says: Eighteen inches.', 18),
      ('is not sure', None),
      ('', None),
  )
  def test_answer_becomes_a_number(self, text, inches):
    design = simulation.Design(planted=None, generations=1, lights=1)
    model = _FakeModel(lambda prompt: text)

    answers, _ = simulation.run_group(model, _embedder, design)

    self.assertEqual({answer.inches for answer in answers}, {inches})
    said = f'{inches} inches' if inches else 'nothing'
    self.assertIn(f'Light 1: {design.names[0]} says {said}.', model.prompts[1])

  # Just before somebody leaves, while the researcher talks to them alone, and
  # in the middle of a generation.
  @parameterized.parameters(31, 32, 40)
  def test_group_goes_on_after_a_checkpoint(self, step):
    design = simulation.Design(generations=6, lights=2)
    expected, _ = simulation.run_group(
        _FakeModel(_name_a_lower_number), _embedder, design
    )

    model = _FakeModel(_name_a_lower_number)
    first = _create_simulation(design, model)
    first.play(max_steps=step)
    checkpoint = json.loads(json.dumps(first.make_checkpoint_data()))
    second = _create_simulation(design, model)
    second.load_from_checkpoint(checkpoint)
    second.play()

    self.assertEqual(simulation.get_study(second).answers, expected)
    self.assertEmpty(second.get_entities())

  def test_design_is_checked(self):
    with self.assertRaisesRegex(ValueError, 'There are only 16 people'):
      simulation.Design(generations=14)
    with self.assertRaisesRegex(ValueError, 'Unknown perception: smell'):
      simulation.Design(perception='smell')


if __name__ == '__main__':
  absltest.main()
