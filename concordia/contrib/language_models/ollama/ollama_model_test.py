# Copyright 2024 DeepMind Technologies Limited.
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

"""Choice-contract regression tests; no live Ollama calls."""

import importlib
import importlib.util
import json
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.language_model import language_model

_OLLAMA_INSTALLED = importlib.util.find_spec('ollama') is not None


def _answer(before, options, after, *, thinking=()):
  """An answer from Ollama with log probabilities.

  Args:
    before: The tokens before the choice.
    options: The probability of each token that could come next. The first one
      is part of the answer.
    after: The tokens after it.
    thinking: Tokens of the reasoning trace, which has log probabilities too.

  Returns:
    The response.
  """

  def token(options):
    top = [{'token': t, 'logprob': math.log(p)} for t, p in options.items()]
    return {**top[0], 'top_logprobs': top}

  chosen = next(iter(options))
  return {
      'response': ''.join((*before, chosen, *after)),
      'logprobs': [
          *(token({t: 0.9, 'x': 0.1}) for t in (*thinking, *before)),
          token(options),
          *(token({t: 0.9, 'x': 0.1}) for t in after),
      ],
  }


@absltest.skipIf(not _OLLAMA_INSTALLED, 'ollama is not installed')
class OllamaChoiceTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # Imported here rather than at module level so that collecting this file
    # does not require the optional ollama dependency.
    self.ollama_model = importlib.import_module(
        'concordia.contrib.language_models.ollama.ollama_model'
    )
    client_patch = mock.patch.object(self.ollama_model.ollama, 'Client')
    self.client = client_patch.start().return_value
    self.addCleanup(client_patch.stop)
    self.model = self.ollama_model.OllamaLanguageModel('test-model')

  def test_schema_uses_response_keys_not_labels_in_prompt(self):
    self.client.generate.return_value = {'response': '{"choice":"b"}'}
    result = self.model.sample_choice('(a) ACCEPT (b) DECLINE', ['a', 'b'])
    self.assertEqual(result[:2], (1, 'b'))
    args = self.client.generate.call_args.kwargs
    self.assertEqual(args['format']['properties']['choice']['enum'], ['a', 'b'])
    self.assertEqual(args['format']['required'], ['choice'])
    self.assertIn('["a", "b"]', args['prompt'])
    self.client.generate.assert_called_once()

  @parameterized.parameters('ACCEPT', 'one quiet song', 'қабылдау')
  def test_arbitrary_exact_response_strings(self, value):
    self.client.generate.return_value = {
        'response': json.dumps({'choice': value})
    }
    self.assertEqual(
        self.model.sample_choice('choose', ['other', value])[:2], (1, value)
    )

  @parameterized.parameters(
      (['yes', ' yes'], ' yes', (1, ' yes')),
      (['yes', 'yes\n'], 'yes\n', (1, 'yes\n')),
      (['no', 'yes'], ' yes ', (1, 'yes')),
  )
  def test_exact_match_wins_before_whitespace_is_stripped(
      self, responses, returned, expected
  ):
    self.client.generate.return_value = {
        'response': json.dumps({'choice': returned})
    }
    self.assertEqual(
        self.model.sample_choice('choose', responses)[:2], expected
    )
    self.client.generate.assert_called_once()

  @parameterized.parameters('a)', '(a)', 'Answer: (a)')
  def test_legacy_decorated_letters_use_existing_extractor(self, value):
    self.client.generate.return_value = {
        'response': json.dumps({'choice': value})
    }
    self.assertEqual(
        self.model.sample_choice('choose', ['a', 'b'])[:2], (0, 'a')
    )

  @parameterized.parameters(
      'null',
      '[]',
      '"a"',
      '{}',
      '{"choice":1}',
      '{"choice":[]}',
      '{"choice":"ACCEPT"}',
      'not json',
  )
  def test_invalid_response_retries_without_guessing(self, invalid):
    self.client.generate.side_effect = [
        {'response': invalid},
        {'response': '{"choice":"b"}'},
    ]
    self.assertEqual(
        self.model.sample_choice('(a) ACCEPT (b) DECLINE', ['a', 'b'])[:2],
        (1, 'b'),
    )
    self.assertEqual(self.client.generate.call_count, 2)

  def test_exhaustion_keeps_failure_instead_of_defaulting(self):
    self.client.generate.return_value = {'response': '{"choice":"ACCEPT"}'}
    with self.assertRaises(language_model.InvalidResponseError):
      self.model.sample_choice('(a) ACCEPT (b) DECLINE', ['a', 'b'])
    self.assertEqual(self.client.generate.call_count, 20)

  @parameterized.parameters(None, 0, 20260925)
  def test_sampling_seed_is_forwarded_without_changing_default(self, seed):
    self.client.generate.return_value = {'response': 'Hello'}
    self.assertEqual(self.model.sample_text('speak', seed=seed), 'Hello')
    text_options = self.client.generate.call_args.kwargs['options']
    self.client.generate.side_effect = [
        {'response': 'invalid'},
        {'response': '{"choice":"b"}'},
    ]
    self.assertEqual(
        self.model.sample_choice('choose', ['a', 'b'], seed=seed)[:2],
        (1, 'b'),
    )
    options = [text_options] + [
        call.kwargs['options']
        for call in self.client.generate.call_args_list[-2:]
    ]
    for option in options:
      if seed is None:
        self.assertNotIn('seed', option)
      else:
        self.assertEqual(option['seed'], seed)

  @parameterized.parameters(None, False, True)
  def test_optional_thinking_control_applies_to_text_and_choice(self, think):
    model = self.ollama_model.OllamaLanguageModel('test-model', think=think)
    self.client.generate.return_value = {
        'response': 'Hello',
        'thinking': 'private reasoning',
    }
    self.assertEqual(model.sample_text('speak'), 'Hello')
    text_args = self.client.generate.call_args.kwargs
    self.client.generate.return_value = {
        'response': '{"choice":"a"}',
        'thinking': 'private reasoning',
    }
    self.assertEqual(model.sample_choice('choose', ['a', 'b'])[:2], (0, 'a'))
    choice_args = self.client.generate.call_args.kwargs
    for args in (text_args, choice_args):
      if think is None:
        self.assertNotIn('think', args)
      else:
        self.assertIs(args['think'], think)

  @parameterized.parameters({'value': 1}, {'value': 'false'}, {'value': []})
  def test_invalid_thinking_control_is_rejected(self, value):
    with self.assertRaisesRegex(ValueError, 'think must'):
      self.ollama_model.OllamaLanguageModel('test-model', think=value)

  @parameterized.named_parameters(
      ('letter', ('{"', 'choice', '":', ' "'), {'b': 0.6, 'a': 0.2}, ('"}',)),
      ('quote', ('{', '"choice"', ':'), {'"b': 0.6, '"a': 0.2}, ('"}',)),
      ('rest', ('{"choice":\n "',), {'b"}': 0.6, 'a"}': 0.2}, ()),
      ('whole', (), {'{"choice":"b"}': 0.6, '{"choice":"a"}': 0.2}, ()),
      ('parts', ('{"choice": "',), {'b': 0.5, 'a': 0.2, 'b"}': 0.1}, ('"}',)),
      (
          'others',
          ('{"choice": "',),
          {'b': 0.06, 'A': 0.5, 'both': 0.3, 'a': 0.02, 'c': 0.01},
          ('"}',),
      ),
      # Parts of characters cannot start "a" or "b".
      (
          'parts_of_characters',
          ('{"choice": "',),
          {'b': 0.06, '': 0.5, '\ufffd': 0.3, 'a': 0.02},
          ('"}',),
      ),
  )
  def test_info_has_the_probability_of_each_response(
      self, before, options, after
  ):
    self.client.generate.return_value = _answer(before, options, after)
    index, response, info = self.model.sample_choice('choose', ['a', 'b'])
    self.assertEqual((index, response), (1, 'b'))
    self.assertCountEqual(info, ['p_0', 'p_1'])
    self.assertAlmostEqual(info['p_0'], 0.25)
    self.assertAlmostEqual(info['p_1'], 0.75)
    kwargs = self.client.generate.call_args.kwargs
    self.assertIs(kwargs['logprobs'], True)
    self.assertEqual(kwargs['top_logprobs'], 20)

  def test_probabilities_of_words(self):
    self.client.generate.return_value = _answer(
        ('{"choice": "',), {'жо': 0.3, 'қа': 0.6, 'wait': 0.1}, ('қ"}',)
    )
    _, response, info = self.model.sample_choice(
        'choose', ['қабылдау', 'жоқ', 'wait for Ines']
    )
    self.assertEqual(response, 'жоқ')
    for index, probability in enumerate((0.6, 0.3, 0.1)):
      self.assertAlmostEqual(info[f'p_{index}'], probability)

  def test_probabilities_come_from_the_answer_not_from_the_thinking(self):
    self.client.generate.return_value = _answer(
        ('{"choice": "',),
        {'a': 0.8, 'b': 0.2},
        ('"}',),
        thinking=('Maybe {"choice": "', 'b', '"}? ', 'No.\n'),
    )
    info = self.model.sample_choice('choose', ['a', 'b'])[2]
    self.assertAlmostEqual(info['p_0'], 0.8)

  def test_probabilities_come_from_the_attempt_that_is_used(self):
    self.client.generate.side_effect = [
        _answer(('{"choice": "',), {'x': 0.9, 'a': 0.1}, ('"}',)),
        _answer(('{"choice": "',), {'b': 0.7, 'a': 0.3}, ('"}',)),
    ]
    info = self.model.sample_choice('choose', ['a', 'b'])[2]
    self.assertAlmostEqual(info['p_1'], 0.7)

  @parameterized.named_parameters(
      # Both responses start with "yes".
      ('shared', ['yes', 'yes, but'], {'yes': 0.9, 'no': 0.1}, 0.0),
      # 'b' is not listed, but it could be as likely as the last alternative.
      ('unlisted', ['yes', 'b'], {'yes': 0.3}, 0.01),
      ('no_alternatives', ['yes', 'b'], None, 0.0),
      ('no_logprobs', ['yes', 'b'], {}, 0.0),
  )
  def test_unknown_probabilities_are_left_out(self, responses, options, rest):
    answer = _answer(('{"choice": "',), options or {'yes': 0.9}, ('"}',))
    if options is None:
      answer['logprobs'][1]['top_logprobs'] = None
    elif not options:
      answer['logprobs'] = None
    elif rest:
      answer['logprobs'][1]['top_logprobs'] += [
          {'token': f'z{i}', 'logprob': math.log(rest)} for i in range(19)
      ]
    self.client.generate.return_value = answer
    self.assertEqual(
        self.model.sample_choice('choose', responses), (0, 'yes', {})
    )

  @parameterized.named_parameters(('empty', ''), ('replaced', '\ufffd'))
  def test_part_of_a_character_may_start_a_response(self, part):
    self.client.generate.return_value = _answer(
        ('{"choice": "',), {'no': 0.1, part: 0.9}, ('"}',)
    )
    self.assertEqual(
        self.model.sample_choice('choose', ['🙂', 'no']), (1, 'no', {})
    )

  def test_character_that_takes_several_tokens(self):
    # The emoji is sent as one token with the alternatives of its last part.
    answer = _answer(('{"choice": "',), {'\ufffd': 0.9, 'no': 0.01}, ('"}',))
    answer['response'] = '{"choice": "🙂"}'
    answer['logprobs'][1]['token'] = '🙂'
    self.client.generate.return_value = answer
    self.assertEqual(
        self.model.sample_choice('choose', ['🙂', 'no']), (0, '🙂', {})
    )

  def test_unlisted_response_is_unlikely_if_the_last_alternative_is(self):
    answer = _answer(('{"choice": "',), {'a': 0.9}, ('"}',))
    answer['logprobs'][1]['top_logprobs'] += [
        {'token': f'z{i}', 'logprob': math.log(1e-5)} for i in range(19)
    ]
    self.client.generate.return_value = answer
    self.assertEqual(
        self.model.sample_choice('choose', ['a', 'b'])[2],
        {'p_0': 1.0, 'p_1': 0.0},
    )

  def test_empty_choices_fail_before_model_request(self):
    with self.assertRaises(ValueError):
      self.model.sample_choice('choose', [])
    self.client.generate.assert_not_called()


if __name__ == '__main__':
  absltest.main()
