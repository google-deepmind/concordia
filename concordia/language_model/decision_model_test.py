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

from collections.abc import Callable, Mapping
import types
from typing import Any

from absl.testing import absltest
from concordia.language_model import decision_model
from concordia.language_model import no_language_model


class FakeClient:
  """Records requests and answers them with `respond(request)`."""

  def __init__(self, respond: Callable[[dict[str, Any]], Any]):
    self.requests: list[dict[str, Any]] = []
    self._respond = respond

  def create(
      self,
      *,
      model: str,
      input: str,  # pylint: disable=redefined-builtin
      questions: Mapping[str, Mapping[str, Any]],
  ) -> Any:
    request = {'model': model, 'input': input, 'questions': dict(questions)}
    self.requests.append(request)
    return self._respond(request)


def _choice_response(probabilities: Mapping[str, float]) -> dict[str, Any]:
  return {
      'answers': {
          'answer': {
              'type': 'choice',
              'choice': max(probabilities, key=lambda k: probabilities[k]),
              'confidence': max(probabilities.values()),
              'probabilities': dict(probabilities),
          }
      }
  }


class DecisionModelTest(absltest.TestCase):

  def test_request_uses_decisions_api_schema(self):
    client = FakeClient(
        lambda _: {
            'answers': {
                'is_raining': {'type': 'noul', 'noul': 0.8, 'confidence': 0.8},
                'colour': {
                    'type': 'choice',
                    'choice': 'red',
                    'confidence': 0.75,
                    'probabilities': {'red': 0.75, 'blue': 0.25},
                },
                'mood': {
                    'type': 'score',
                    'score': 1.5,
                    'confidence': 0.5,
                    'legend': {'0': 'sad', '1': 'neutral', '2': 'happy'},
                    'probabilities': {'0': 0.0, '1': 0.5, '2': 0.5},
                },
            }
        }
    )
    model = decision_model.DecisionModel(client)
    answers = model.evaluate(
        'It is pouring outside.',
        {
            'is_raining': decision_model.Noul(
                'Is it raining?', true_description='Rain is falling.'
            ),
            'colour': decision_model.Choice(
                'Which colour?', {'red': 'Red', 'blue': ''}
            ),
            'mood': decision_model.Score(
                'How happy?', ['sad', 'neutral', 'happy']
            ),
        },
    )
    self.assertEqual(
        client.requests,
        [{
            'model': 'models/gemini-decision-1',
            'input': 'It is pouring outside.',
            'questions': {
                'is_raining': {
                    'type': 'noul',
                    'instructions': 'Is it raining?',
                    'criteria': {'true_description': 'Rain is falling.'},
                },
                'colour': {
                    'type': 'choice',
                    'instructions': 'Which colour?',
                    'criteria': {'red': 'Red', 'blue': ''},
                },
                'mood': {
                    'type': 'score',
                    'instructions': 'How happy?',
                    'criteria': ['sad', 'neutral', 'happy'],
                },
            },
        }],
    )
    self.assertEqual(answers['is_raining'].probability, 0.8)
    self.assertEqual(answers['is_raining'].choice, 'true')
    self.assertAlmostEqual(answers['is_raining'].probabilities['false'], 0.2)
    self.assertEqual(answers['colour'].choice, 'red')
    self.assertEqual(
        answers['colour'].probabilities, {'red': 0.75, 'blue': 0.25}
    )
    self.assertEqual(answers['mood'].score, 1.5)
    self.assertEqual(answers['mood'].kind, 'score')

  def test_accepts_sdk_style_attribute_objects(self):
    ns = types.SimpleNamespace
    client = FakeClient(
        lambda _: ns(
            prompt_feedback=None,
            answers={
                'q': ns(
                    type='choice',
                    choice='a',
                    confidence=0.9,
                    probabilities={'a': 0.9, 'b': 0.1},
                ),
            },
        )
    )
    answers = decision_model.DecisionModel(client).evaluate(
        'state', {'q': decision_model.Choice('?', {'a': '', 'b': ''})}
    )
    self.assertAlmostEqual(answers['q'].probabilities['a'], 0.9)

  def test_unsafe_keys_are_mapped_and_restored(self):
    def respond(request):
      (wire_key,) = request['questions']
      return {'answers': {wire_key: {'type': 'noul', 'noul': 0.3}}}

    client = FakeClient(respond)
    answers = decision_model.DecisionModel(client).evaluate(
        '', {'has spaces?': decision_model.Noul('Q')}
    )
    self.assertEqual(list(client.requests[0]['questions']), ['q_0'])
    self.assertEqual(client.requests[0]['input'], decision_model.EMPTY_INPUT)
    self.assertEqual(answers['has spaces?'].probability, 0.3)

  def test_key_with_trailing_newline_is_mapped(self):
    def respond(request):
      (wire_key,) = request['questions']
      return {'answers': {wire_key: {'type': 'noul', 'noul': 0.3}}}

    client = FakeClient(respond)
    answers = decision_model.DecisionModel(client).evaluate(
        'x', {'key\n': decision_model.Noul('Q')}
    )
    self.assertEqual(list(client.requests[0]['questions']), ['q_0'])
    self.assertEqual(answers['key\n'].probability, 0.3)

  def test_blocked_prompt_raises(self):
    client = FakeClient(
        lambda _: {
            'prompt_feedback': {
                'block_reason': 'SAFETY',
                'block_reason_message': 'unsafe',
            }
        }
    )
    with self.assertRaisesRegex(decision_model.DecisionError, 'unsafe'):
      decision_model.DecisionModel(client).evaluate(
          's', {'q': decision_model.Noul('Q')}
      )

  def test_client_error_raises(self):
    def respond(_):
      raise ConnectionError('boom')

    with self.assertRaisesRegex(decision_model.DecisionError, 'boom'):
      decision_model.DecisionModel(FakeClient(respond)).evaluate(
          's', {'q': decision_model.Noul('Q')}
      )

  def test_missing_answer_raises(self):
    client = FakeClient(lambda _: {'answers': {}})
    with self.assertRaisesRegex(decision_model.DecisionError, 'no answer'):
      decision_model.DecisionModel(client).evaluate(
          's', {'q': decision_model.Noul('Q')}
      )

  def test_mismatched_choice_keys_raise(self):
    client = FakeClient(lambda _: _choice_response({'a': 0.5, 'z': 0.5}))
    with self.assertRaisesRegex(decision_model.DecisionError, 'mismatch'):
      decision_model.DecisionModel(client).evaluate(
          's', {'answer': decision_model.Choice('?', {'a': '', 'b': ''})}
      )

  def test_wrong_answer_type_raises(self):
    client = FakeClient(
        lambda _: {'answers': {'q': {'type': 'noul', 'noul': 0.5}}}
    )
    with self.assertRaisesRegex(decision_model.DecisionError, 'score'):
      decision_model.DecisionModel(client).evaluate(
          's', {'q': decision_model.Score('?', ['lo', 'hi'])}
      )

  def test_negative_or_nonfinite_probabilities_raise(self):
    for bad_probs in (
        {'a': -0.5, 'b': 1.5},
        {'a': float('nan'), 'b': 1.0},
        {'a': float('inf'), 'b': 0.5},
    ):
      client = FakeClient(lambda _, p=bad_probs: _choice_response(p))
      with self.assertRaisesRegex(
          decision_model.DecisionError, 'Unnormalisable'
      ):
        decision_model.DecisionModel(client).evaluate(
            's', {'answer': decision_model.Choice('?', {'a': '', 'b': ''})}
        )

  def test_question_validation(self):
    with self.assertRaises(ValueError):
      decision_model.Choice('?', {'only': ''})
    with self.assertRaises(ValueError):
      decision_model.Choice('?', {' padded': '', 'b': ''})
    with self.assertRaises(ValueError):
      decision_model.Score('?', ['one'])
    with self.assertRaises(ValueError):
      decision_model.Score('?', ['ok', ' '])


class DecisionLanguageModelTest(absltest.TestCase):

  def _model(self, probabilities, **kwargs):
    client = FakeClient(lambda _: _choice_response(probabilities))
    return client, decision_model.DecisionLanguageModel(
        decision_model.DecisionModel(client), **kwargs
    )

  def test_argmax_returns_mode_and_distribution(self):
    client, model = self._model(
        {'o0': 0.1, 'o1': 0.7, 'o2': 0.2}, mode='argmax'
    )
    idx, response, info = model.sample_choice('Pick one.', ['x', 'y', 'z'])
    self.assertEqual((idx, response), (1, 'y'))
    self.assertAlmostEqual(info['p_1'], 0.7)
    self.assertEqual(info['decision_model'], 'models/gemini-decision-1')
    request = client.requests[0]
    self.assertEqual(request['input'], 'Pick one.')
    self.assertEqual(
        request['questions']['answer']['criteria'],
        {'o0': 'x', 'o1': 'y', 'o2': 'z'},
    )

  def test_seeded_sampling_is_reproducible_and_follows_distribution(self):
    _, model = self._model({'o0': 0.25, 'o1': 0.75})
    first = [model.sample_choice('p', ['a', 'b'], seed=s)[0] for s in range(50)]
    second = [
        model.sample_choice('p', ['a', 'b'], seed=s)[0] for s in range(50)
    ]
    self.assertEqual(first, second)
    self.assertIn(0, first)
    self.assertIn(1, first)
    self.assertGreater(first.count(1), first.count(0))

  def test_single_response_needs_no_call(self):
    client, model = self._model({'o0': 1.0, 'o1': 0.0})
    self.assertEqual(
        model.sample_choice('p', ['only']), (0, 'only', {'p_0': 1.0})
    )
    self.assertEqual(client.requests, [])

  def test_sample_text_without_text_model_raises(self):
    _, model = self._model({'o0': 0.5, 'o1': 0.5})
    with self.assertRaises(decision_model.DecisionError):
      model.sample_text('Hello')

  def test_sample_text_delegates(self):
    _, model = self._model(
        {'o0': 0.5, 'o1': 0.5},
        text_model=no_language_model.NoLanguageModel(),
    )
    self.assertEqual(model.sample_text('Hello'), '')


if __name__ == '__main__':
  absltest.main()
