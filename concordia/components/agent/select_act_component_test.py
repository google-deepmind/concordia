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

"""Tests for SelectActComponent."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.components.agent import select_act_component
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib


def _make_model(text: str = '', choice: int = 0) -> mock.MagicMock:
  """Returns a model that samples `text` and picks the `choice`-th option."""
  model = mock.create_autospec(
      language_model.LanguageModel, instance=True, spec_set=True
  )
  model.sample_text.return_value = text
  model.sample_choice.side_effect = lambda prompt, responses, **_: (
      choice,
      responses[choice],
      {},
  )
  return model


class SelectActComponentTest(parameterized.TestCase):

  def _make_component(self, model, **kwargs):
    component = select_act_component.SelectActComponent(
        model=model, key='Selected', **kwargs
    )
    entity = mock.MagicMock()
    entity.name = 'Alice'
    component.set_entity(entity)
    self.log = []
    component.set_logging_channel(self.log.append)
    return component

  def _prompt(self, model, method='sample_text') -> str:
    return getattr(model, method).call_args.kwargs['prompt']

  def test_prompt_holds_only_the_selected_context(self):
    model = _make_model(text='waves.')
    component = self._make_component(model)

    component.get_action_attempt(
        contexts={'Selected': 'The chosen context.', 'Other': 'Ignored.'},
        action_spec=entity_lib.free_action_spec(
            call_to_action='What does {name} do?'
        ),
    )

    prompt = self._prompt(model)
    self.assertIn('The chosen context.', prompt)
    self.assertNotIn('Ignored.', prompt)
    self.assertIn('What does Alice do?', prompt)

  def test_missing_selected_key_raises(self):
    component = self._make_component(_make_model())

    with self.assertRaises(KeyError):
      component.get_action_attempt(
          contexts={'Other': 'Only this one.'},
          action_spec=entity_lib.free_action_spec(call_to_action='Act.'),
      )

  def test_free_action_is_prefixed_with_entity_name(self):
    model = _make_model(text='waves.')
    component = self._make_component(model)

    result = component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.free_action_spec(call_to_action='Act.'),
    )

    self.assertEqual(result, 'Alice waves.')
    self.assertTrue(self._prompt(model).endswith('Alice '))
    self.assertEqual(model.sample_text.call_args.kwargs['terminators'], ())
    self.assertEqual(self.log[-1]['Value'], 'Alice waves.')
    self.assertEqual(self.log[-1]['Summary'], 'Action: Alice waves.')

  def test_free_action_strips_a_repeated_name_from_the_model(self):
    component = self._make_component(_make_model(text='Alice waves.'))

    result = component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.free_action_spec(call_to_action='Act.'),
    )

    self.assertEqual(result, 'Alice waves.')

  def test_free_action_without_prefix(self):
    component = self._make_component(
        _make_model(text='waves.'), prefix_entity_name=False
    )

    result = component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.free_action_spec(call_to_action='Act.'),
    )

    self.assertEqual(result, 'waves.')

  @parameterized.named_parameters(
      ('make_observation', entity_lib.OutputType.MAKE_OBSERVATION),
      ('next_action_spec', entity_lib.OutputType.NEXT_ACTION_SPEC),
      ('resolve', entity_lib.OutputType.RESOLVE),
  )
  def test_game_master_free_types_use_the_free_branch(self, output_type):
    component = self._make_component(
        _make_model(text='text'), prefix_entity_name=False
    )

    result = component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.ActionSpec(
            call_to_action='Act.', output_type=output_type
        ),
    )

    self.assertEqual(result, 'text')

  @parameterized.parameters(0, 1, 2)
  def test_choice_returns_the_chosen_option(self, choice):
    options = ('red', 'green', 'blue')
    model = _make_model(choice=choice)
    component = self._make_component(model, randomize_choices=False)

    result = component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.choice_action_spec(
            call_to_action='Pick a colour.', options=options
        ),
    )

    self.assertEqual(result, options[choice])
    self.assertEqual(self.log[-1]['Value'], options[choice])
    model.sample_text.assert_not_called()

  def test_choice_with_randomized_order_returns_a_listed_option(self):
    options = ('red', 'green', 'blue')
    component = self._make_component(_make_model(choice=0))

    result = component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.choice_action_spec(
            call_to_action='Pick a colour.', options=options
        ),
    )

    self.assertIn(result, options)

  @parameterized.named_parameters(
      ('number', '3.5', '3.5'),
      ('integer', '7', '7.0'),
      ('surrounding_whitespace', ' 2.25 ', '2.25'),
      ('repeated_name', 'Alice 4', '4.0'),
      ('not_a_number', 'about three', 'nan'),
  )
  def test_float(self, sampled, expected):
    component = self._make_component(_make_model(text=sampled))

    result = component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.float_action_spec(call_to_action='How many?'),
    )

    self.assertEqual(result, expected)

  def test_float_logs_the_raw_sample(self):
    component = self._make_component(_make_model(text='about three'))

    component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.float_action_spec(call_to_action='How many?'),
    )

    self.assertEqual(self.log[-1]['Value'], 'about three')

  def test_float_without_prefix(self):
    model = _make_model(text='1.5')
    component = self._make_component(model, prefix_entity_name=False)

    result = component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.float_action_spec(call_to_action='How many?'),
    )

    self.assertEqual(result, '1.5')
    self.assertFalse(self._prompt(model).endswith('Alice '))

  def test_choice_call_to_action_names_the_entity(self):
    model = _make_model(choice=0)
    component = self._make_component(model)

    component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.choice_action_spec(
            call_to_action='Which colour does {name} pick?',
            options=('red', 'green'),
        ),
    )

    prompt = self._prompt(model, method='sample_choice')
    self.assertIn('Which colour does Alice pick?', prompt)
    self.assertNotIn('{name}', prompt)

  def test_float_call_to_action_names_the_entity(self):
    model = _make_model(text='2')
    component = self._make_component(model)

    component.get_action_attempt(
        contexts={'Selected': 'ctx'},
        action_spec=entity_lib.float_action_spec(
            call_to_action='How many apples does {name} eat?'
        ),
    )

    prompt = self._prompt(model)
    self.assertIn('How many apples does Alice eat?', prompt)
    self.assertNotIn('{name}', prompt)

  def test_logged_prompt_holds_the_context_and_question(self):
    component = self._make_component(_make_model(text='waves.'))

    component.get_action_attempt(
        contexts={'Selected': 'The chosen context.'},
        action_spec=entity_lib.free_action_spec(
            call_to_action='What does {name} do?'
        ),
    )

    logged_prompt = self.log[-1]['Prompt']
    self.assertIsInstance(logged_prompt, list)
    self.assertIn('The chosen context.', logged_prompt)
    self.assertTrue(
        any('What does Alice do?' in line for line in logged_prompt)
    )

  def test_unsupported_output_type_raises(self):
    component = self._make_component(_make_model())

    with self.assertRaisesRegex(NotImplementedError, 'Unsupported output'):
      component.get_action_attempt(
          contexts={'Selected': 'ctx'},
          action_spec=entity_lib.ActionSpec(
              call_to_action='Act.',
              output_type=entity_lib.OutputType.SKIP_THIS_STEP,
          ),
      )

  def test_get_state_round_trips_through_set_state(self):
    source = select_act_component.SelectActComponent(
        model=_make_model(),
        key='A',
        prefix_entity_name=False,
        randomize_choices=False,
    )
    target = select_act_component.SelectActComponent(
        model=_make_model(), key='B'
    )

    target.set_state(source.get_state())

    self.assertEqual(target.get_state(), source.get_state())
    self.assertEqual(
        target.get_state(),
        {'key': 'A', 'prefix_entity_name': False, 'randomize_choices': False},
    )

  def test_set_state_keeps_fields_missing_from_the_state(self):
    component = select_act_component.SelectActComponent(
        model=_make_model(), key='A', prefix_entity_name=False
    )

    component.set_state({'key': 'B'})

    self.assertEqual(
        component.get_state(),
        {'key': 'B', 'prefix_entity_name': False, 'randomize_choices': True},
    )

  def test_set_state_changes_which_context_is_used(self):
    model = _make_model(text='x')
    component = self._make_component(model)
    component.set_state({'key': 'Other'})

    component.get_action_attempt(
        contexts={'Selected': 'first', 'Other': 'second'},
        action_spec=entity_lib.free_action_spec(call_to_action='Act.'),
    )

    self.assertIn('second', self._prompt(model))
    self.assertNotIn('first', self._prompt(model))


if __name__ == '__main__':
  absltest.main()
