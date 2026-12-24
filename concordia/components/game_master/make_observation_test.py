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

"""Tests for MakeObservation."""

from absl.testing import absltest
from absl.testing import parameterized
from concordia.components.game_master import make_observation
from concordia.language_model import no_language_model
from concordia.typing import entity as entity_lib


class NameFromCallToActionTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='once',
          template='What does {name} see?',
          call_to_action='What does Alice see?',
          expected='Alice',
      ),
      dict(
          testcase_name='twice',
          template='What does {name} see? Only what {name} saw.',
          call_to_action='What does Bob Smith see? Only what Bob Smith saw.',
          expected='Bob Smith',
      ),
      dict(
          testcase_name='at_the_end',
          template='Observation for {name}',
          call_to_action='Observation for Alice',
          expected='Alice',
      ),
      dict(
          testcase_name='different_names',
          template='What does {name} see? Only what {name} saw.',
          call_to_action='What does Alice see? Only what Bob saw.',
          expected=None,
      ),
      dict(
          testcase_name='other_text',
          template='What does {name} see?',
          call_to_action='Something else',
          expected=None,
      ),
      dict(
          testcase_name='no_placeholder',
          template='What happens?',
          call_to_action='What happens?',
          expected=None,
      ),
  )
  def test_name_from_call_to_action(self, template, call_to_action, expected):
    self.assertEqual(
        make_observation.name_from_call_to_action(template, call_to_action),
        expected,
    )


class MakeObservationTest(absltest.TestCase):

  def test_template_with_name_twice(self):
    template = 'What does {name} observe now? Only what {name} is aware of.'
    component = make_observation.MakeObservation(
        model=no_language_model.NoLanguageModel(),
        player_names=['Alice', 'Bob'],
        call_to_make_observation=template,
    )
    component.add_to_queue('Alice', 'Alice sees a cat.')

    observation = component.pre_act(
        entity_lib.ActionSpec(
            call_to_action=template.format(name='Alice'),
            output_type=entity_lib.OutputType.MAKE_OBSERVATION,
        )
    )

    self.assertIn('Alice sees a cat.', observation)

  def test_call_to_action_that_does_not_match_raises(self):
    component = make_observation.MakeObservation(
        model=no_language_model.NoLanguageModel(),
        player_names=['Alice'],
    )
    with self.assertRaisesRegex(ValueError, 'call_to_make_observation'):
      component.pre_act(
          entity_lib.ActionSpec(
              call_to_action='Something else',
              output_type=entity_lib.OutputType.MAKE_OBSERVATION,
          )
      )


if __name__ == '__main__':
  absltest.main()
