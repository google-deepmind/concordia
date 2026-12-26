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

"""Tests for ImageTextActComponent."""

import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.components.agent import image_text_act_component
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib

_IMAGE_MARKDOWN = '![image](data:image/png;base64,QUJD)'


def _make_model(
    texts: tuple[str, ...] = (), choice: int = 0
) -> mock.MagicMock:
  """Returns a model that samples `texts` in turn and picks `choice`."""
  model = mock.create_autospec(
      language_model.LanguageModel, instance=True, spec_set=True
  )
  model.sample_text.side_effect = list(texts)
  model.sample_choice.side_effect = lambda prompt, responses, **_: (
      choice,
      responses[choice],
      {},
  )
  return model


def _make_image_model(*results) -> mock.MagicMock:
  """Returns an image model whose calls return (or raise) `results`."""
  model = mock.create_autospec(
      language_model.LanguageModel, instance=True, spec_set=True
  )
  model.sample_text.side_effect = list(results)
  return model


def _pick(answer: str):
  """Returns a `sample_choice` fake that picks the option worded `answer`."""

  def sample_choice(prompt, responses, **_):
    for idx, key in enumerate(responses):
      if f'({key}) {answer}' in prompt:
        return idx, key, {}
    raise AssertionError(f'{answer!r} is not offered in the prompt.')

  return sample_choice


class ImageTextActComponentTest(parameterized.TestCase):

  def _make_component(self, model, **kwargs):
    component = image_text_act_component.ImageTextActComponent(
        model=model, **kwargs
    )
    entity = mock.MagicMock()
    entity.name = 'Alice'
    component.set_entity(entity)
    self.log = []
    component.set_logging_channel(self.log.append)
    return component

  def _act_free(self, component, contexts=None):
    return json.loads(
        component.get_action_attempt(
            contexts=contexts or {'ctx': 'Context.'},
            action_spec=entity_lib.free_action_spec(
                call_to_action='What does {name} post?'
            ),
        )
    )

  # Construction.

  def test_invalid_image_mode_raises(self):
    with self.assertRaisesRegex(ValueError, 'Invalid image_mode'):
      image_text_act_component.ImageTextActComponent(
          model=_make_model(), image_mode='sideways'
      )

  def test_duplicate_component_order_raises(self):
    with self.assertRaisesRegex(ValueError, 'duplicate'):
      image_text_act_component.ImageTextActComponent(
          model=_make_model(), component_order=['a', 'b', 'a']
      )

  # Free actions: ordering.

  def test_image_first_without_image_model(self):
    model = _make_model(texts=('A sunset.', 'shares a photo.'))
    component = self._make_component(model, image_mode='image_first')

    result = self._act_free(component)

    self.assertEqual(result, {'text': 'Alice shares a photo.', 'image': None})
    model.sample_choice.assert_not_called()
    # The text question carries the image description it was conditioned on.
    text_prompt = model.sample_text.call_args_list[1].kwargs['prompt']
    self.assertIn('A sunset.', text_prompt)
    self.assertIn('What does Alice post?', text_prompt)

  def test_text_first_without_image_model(self):
    model = _make_model(texts=('shares a photo.', 'A sunset.'))
    component = self._make_component(model, image_mode='text_first')

    result = self._act_free(component)

    self.assertEqual(result, {'text': 'Alice shares a photo.', 'image': None})
    model.sample_choice.assert_not_called()
    # The image question is built from the text that was just written.
    image_prompt = model.sample_text.call_args_list[1].kwargs['prompt']
    self.assertIn('Alice shares a photo.', image_prompt)

  @parameterized.named_parameters(
      ('image_first', 'Generate image first', ('A sunset.', 'posts.')),
      ('text_first', 'Write text first', ('posts.', 'A sunset.')),
  )
  def test_choice_mode_follows_the_models_ordering(self, answer, texts):
    model = _make_model(texts=texts)
    # The two orderings are shown in a random order, so pick by wording.
    model.sample_choice.side_effect = _pick(answer)
    image_model = _make_image_model(_IMAGE_MARKDOWN)
    component = self._make_component(
        model, image_model=image_model, image_mode='choice'
    )

    result = self._act_free(component)

    self.assertEqual(result, {'text': 'Alice posts.', 'image': _IMAGE_MARKDOWN})
    model.sample_choice.assert_called_once()
    self.assertTrue(
        image_model.sample_text.call_args.kwargs['prompt'].endswith(
            'A sunset.'
        )
    )

  def test_free_text_without_name_prefix(self):
    component = self._make_component(
        _make_model(texts=('posts.', 'A sunset.')),
        image_mode='text_first',
        prefix_entity_name=False,
    )

    self.assertEqual(self._act_free(component)['text'], 'posts.')

  def test_custom_questions_are_used(self):
    model = _make_model(texts=('A cat.', 'posts.'))
    component = self._make_component(
        model,
        image_mode='image_first',
        image_prompt_question='CUSTOM IMAGE QUESTION',
        text_with_image_question=(
            'CUSTOM TEXT QUESTION about {image_description}. '
        ),
    )

    self._act_free(component)

    first, second = (
        call.kwargs['prompt'] for call in model.sample_text.call_args_list
    )
    self.assertIn('CUSTOM IMAGE QUESTION', first)
    self.assertIn('CUSTOM TEXT QUESTION about A cat.', second)

  def test_free_output_is_logged_as_json(self):
    component = self._make_component(
        _make_model(texts=('posts.', 'A sunset.')), image_mode='text_first'
    )

    self._act_free(component)

    self.assertEqual(
        json.loads(self.log[-1]['Value']),
        {'text': 'Alice posts.', 'image': None},
    )

  # Free actions: image generation.

  def test_image_is_normalised_from_the_image_model_reply(self):
    image_model = _make_image_model(
        'Here you go: ![a sunset](data:image/jpeg;base64,WFla) enjoy'
    )
    component = self._make_component(
        _make_model(texts=('posts.', 'A sunset.')),
        image_model=image_model,
        image_mode='text_first',
    )

    result = self._act_free(component)

    self.assertEqual(result['image'], '![image](data:image/jpeg;base64,WFla)')
    prompt = image_model.sample_text.call_args.kwargs['prompt']
    self.assertTrue(prompt.startswith('Generate an image'))
    self.assertTrue(prompt.endswith('A sunset.'))

  def test_image_is_retried_once_when_the_reply_has_no_image(self):
    image_model = _make_image_model('no image here', _IMAGE_MARKDOWN)
    component = self._make_component(
        _make_model(texts=('posts.', 'A sunset.')),
        image_model=image_model,
        image_mode='text_first',
    )

    self.assertEqual(self._act_free(component)['image'], _IMAGE_MARKDOWN)
    self.assertEqual(image_model.sample_text.call_count, 2)

  def test_image_is_retried_once_when_the_image_model_raises(self):
    image_model = _make_image_model(RuntimeError('quota'), _IMAGE_MARKDOWN)
    component = self._make_component(
        _make_model(texts=('posts.', 'A sunset.')),
        image_model=image_model,
        image_mode='text_first',
    )

    self.assertEqual(self._act_free(component)['image'], _IMAGE_MARKDOWN)

  def test_placeholder_after_every_attempt_fails(self):
    image_model = _make_image_model(RuntimeError('quota'), 'still no image')
    component = self._make_component(
        _make_model(texts=('posts.', 'A sunset.')),
        image_model=image_model,
        image_mode='text_first',
    )

    self.assertEqual(
        self._act_free(component)['image'], 'FAILED TO MAKE AN IMAGE'
    )
    self.assertEqual(image_model.sample_text.call_count, 2)

  # Context assembly.

  def test_contexts_follow_component_order_then_sorted_rest(self):
    model = _make_model(texts=('posts.', 'A sunset.'))
    component = self._make_component(
        model, image_mode='text_first', component_order=['b', 'a']
    )

    self._act_free(
        component,
        contexts={'a': 'CTX_A', 'd': 'CTX_D', 'b': 'CTX_B', 'c': 'CTX_C'},
    )

    prompt = model.sample_text.call_args_list[0].kwargs['prompt']
    positions = [prompt.index(f'CTX_{k}') for k in 'BACD']
    self.assertEqual(positions, sorted(positions))

  def test_empty_contexts_are_left_out(self):
    model = _make_model(texts=('posts.', 'A sunset.'))
    component = self._make_component(model, image_mode='text_first')

    self._act_free(component, contexts={'a': 'CTX_A', 'b': '', 'c': 'CTX_C'})

    prompt = model.sample_text.call_args_list[0].kwargs['prompt']
    self.assertIn('CTX_A\nCTX_C', prompt)

  # Choice and float actions.

  def test_choice_returns_the_chosen_option_and_makes_no_image(self):
    image_model = _make_image_model()
    model = _make_model(choice=1)
    component = self._make_component(
        model, image_model=image_model, randomize_choices=False
    )

    result = component.get_action_attempt(
        contexts={'ctx': 'Context.'},
        action_spec=entity_lib.choice_action_spec(
            call_to_action='Which does {name} pick?', options=('x', 'y', 'z')
        ),
    )

    self.assertEqual(result, 'y')
    self.assertIn(
        'Which does Alice pick?', model.sample_choice.call_args.kwargs['prompt']
    )
    image_model.sample_text.assert_not_called()

  @parameterized.named_parameters(
      ('number', '3.5', '3.5'),
      ('repeated_name', 'Alice 4', '4.0'),
      ('not_a_number', 'a few', 'nan'),
  )
  def test_float(self, sampled, expected):
    image_model = _make_image_model()
    component = self._make_component(
        _make_model(texts=(sampled,)), image_model=image_model
    )

    result = component.get_action_attempt(
        contexts={'ctx': 'Context.'},
        action_spec=entity_lib.float_action_spec(call_to_action='How many?'),
    )

    self.assertEqual(result, expected)
    image_model.sample_text.assert_not_called()

  def test_unsupported_output_type_raises(self):
    component = self._make_component(_make_model())

    with self.assertRaisesRegex(NotImplementedError, 'Unsupported output'):
      component.get_action_attempt(
          contexts={'ctx': 'Context.'},
          action_spec=entity_lib.skip_this_step_action_spec(),
      )

  # State.

  def test_get_context_concat_order(self):
    component = image_text_act_component.ImageTextActComponent(
        model=_make_model(), component_order=['b', 'a']
    )

    self.assertEqual(component.get_context_concat_order(), ('b', 'a'))

  def test_get_state_round_trips_through_set_state(self):
    source = image_text_act_component.ImageTextActComponent(
        model=_make_model(),
        image_mode='text_first',
        component_order=['b', 'a'],
        prefix_entity_name=False,
        randomize_choices=False,
    )
    target = image_text_act_component.ImageTextActComponent(
        model=_make_model()
    )

    target.set_state(source.get_state())

    self.assertEqual(target.get_state(), source.get_state())
    self.assertEqual(
        target.get_state(),
        {
            'component_order': ['b', 'a'],
            'prefix_entity_name': False,
            'randomize_choices': False,
            'image_mode': 'text_first',
        },
    )

  def test_set_state_rejects_an_invalid_image_mode(self):
    component = image_text_act_component.ImageTextActComponent(
        model=_make_model(), image_mode='text_first'
    )

    with self.assertRaisesRegex(ValueError, 'Invalid image_mode'):
      component.set_state({'image_mode': 'sideways'})
    self.assertEqual(component.get_state()['image_mode'], 'text_first')

  def test_set_state_with_an_invalid_image_mode_changes_nothing(self):
    component = image_text_act_component.ImageTextActComponent(
        model=_make_model(), image_mode='text_first', prefix_entity_name=True
    )
    before = component.get_state()

    with self.assertRaisesRegex(ValueError, 'Invalid image_mode'):
      component.set_state({
          'component_order': ['other'],
          'prefix_entity_name': False,
          'randomize_choices': False,
          'image_mode': 'sideways',
      })
    self.assertEqual(component.get_state(), before)

  def test_set_state_image_mode_changes_the_ordering(self):
    model = _make_model(texts=('posts.', 'A sunset.'))
    component = self._make_component(model, image_mode='image_first')
    component.set_state({'image_mode': 'text_first'})

    result = self._act_free(component)

    self.assertEqual(result['text'], 'Alice posts.')
    model.sample_choice.assert_not_called()


if __name__ == '__main__':
  absltest.main()
