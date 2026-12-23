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

"""Tests for ollama_decision_model (offline, fake Ollama client)."""

from collections.abc import Mapping
import importlib
import importlib.util
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from concordia.language_model import decision_model

_OLLAMA_INSTALLED = importlib.util.find_spec('ollama') is not None


def _answer(question: Mapping[str, Any]) -> types.SimpleNamespace:
  """Answers like Ollama. The last option gets 0.7, the others the rest."""
  if question['type'] == 'noul':
    return types.SimpleNamespace(type='noul', noul=0.7)
  criteria = question['criteria']
  if question['type'] == 'score':
    criteria = [str(level) for level in range(len(criteria))]
  *others, last = criteria
  probabilities = {option: 0.3 / len(others) for option in others} | {last: 0.7}
  if question['type'] == 'choice':
    return types.SimpleNamespace(
        type='choice', choice=last, probabilities=probabilities, confidence=0.1
    )
  return types.SimpleNamespace(
      type='score', score=1.0, probabilities=probabilities, confidence=0.1
  )


class FakeOllamaClient:

  def __init__(self):
    self.requests: list[dict[str, Any]] = []

  def systemone(self, **request) -> types.SimpleNamespace:
    self.requests.append(request)
    return types.SimpleNamespace(
        model=request['model'],
        answers={k: _answer(q) for k, q in request['questions'].items()},
    )


@absltest.skipIf(not _OLLAMA_INSTALLED, 'ollama is not installed')
class OllamaDecisionModelTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # Imported here rather than at module level so that collecting this file
    # does not require the optional ollama dependency.
    self.ollama_decision_model = importlib.import_module(
        'concordia.contrib.language_models.ollama.ollama_decision_model'
    )
    self.ollama_client = FakeOllamaClient()
    self.client = self.ollama_decision_model.OllamaDecisions(self.ollama_client)

  def test_typed_questions_are_sent_in_the_schema_of_ollama(self):
    model = self.ollama_decision_model.make_decision_model(client=self.client)
    answers = model.evaluate(
        'Alice skipped lunch.',
        {
            'busy': decision_model.Noul('Is Alice busy?', 'busy', 'not busy'),
            'hungry': decision_model.Noul('Is Alice hungry?'),
            'mood': decision_model.Choice(
                'How is Alice?', {'fine': 'She is well.', 'tired': ''}
            ),
            'diligent': decision_model.Score(
                'How diligent is Alice?', ['not at all', 'somewhat', 'very']
            ),
        },
    )
    (request,) = self.ollama_client.requests
    self.assertEqual(request['model'], 'nimble')
    self.assertEqual(request['state'], 'Alice skipped lunch.')
    self.assertEqual(
        request['questions'],
        {
            'busy': {
                'type': 'noul',
                'instructions': 'Is Alice busy?',
                'criteria': {'true': 'busy', 'false': 'not busy'},
            },
            'hungry': {'type': 'noul', 'instructions': 'Is Alice hungry?'},
            'mood': {
                'type': 'choice',
                'instructions': 'How is Alice?',
                'criteria': {'fine': 'She is well.', 'tired': ''},
            },
            'diligent': {
                'type': 'score',
                'instructions': 'How diligent is Alice?',
                'criteria': ['not at all', 'somewhat', 'very'],
            },
        },
    )
    self.assertAlmostEqual(answers['busy'].probability, 0.7)
    self.assertEqual(answers['mood'].choice, 'tired')
    self.assertAlmostEqual(answers['mood'].probabilities['fine'], 0.3)
    self.assertAlmostEqual(answers['diligent'].score, 0.15 + 2 * 0.7)

  def test_sample_choice_is_one_decision_call(self):
    model = self.ollama_decision_model.OllamaDecisionLanguageModel(
        'tev1', client=self.client, mode='argmax'
    )
    idx, response, info = model.sample_choice('Pick.', ['a', 'b'])
    self.assertEqual((idx, response), (1, 'b'))
    self.assertAlmostEqual(info['p_1'], 0.7)
    self.assertLen(self.ollama_client.requests, 1)
    self.assertEqual(self.ollama_client.requests[0]['model'], 'tev1')

  def test_error_of_the_server_is_a_decision_error(self):
    self.ollama_client.systemone = mock.Mock(
        side_effect=RuntimeError("model 'nimble' not found")
    )
    model = self.ollama_decision_model.make_decision_model(client=self.client)
    with self.assertRaisesRegex(decision_model.DecisionError, 'not found'):
      model.evaluate('Alice.', {'q': decision_model.Noul('Is she tall?')})

  def test_default_client_is_the_local_server(self):
    with mock.patch.object(
        self.ollama_decision_model.ollama, 'Client'
    ) as mock_client:
      self.ollama_decision_model.make_decision_model()
    mock_client.assert_called_once_with()


if __name__ == '__main__':
  absltest.main()
