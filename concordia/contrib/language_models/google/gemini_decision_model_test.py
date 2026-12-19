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

"""Tests for gemini_decision_model (offline, fake decisions client)."""

from collections.abc import Mapping
import importlib
import importlib.util
from typing import Any
from unittest import mock

from absl.testing import absltest

# find_spec('google.genai') raises when no `google` package is installed at all,
# so check the parent namespace first.
_GENAI_INSTALLED = (
    importlib.util.find_spec('google') is not None
    and importlib.util.find_spec('google.genai') is not None
)


class FakeDecisionsClient:

  def __init__(self):
    self.requests: list[dict[str, Any]] = []

  def create(
      self,
      *,
      model: str,
      input: str,  # pylint: disable=redefined-builtin
      questions: Mapping[str, Mapping[str, Any]],
  ) -> dict[str, Any]:
    self.requests.append(
        {'model': model, 'input': input, 'questions': dict(questions)}
    )
    return {
        'answers': {
            'answer': {
                'type': 'choice',
                'choice': 'o1',
                'confidence': 0.9,
                'probabilities': {'o0': 0.1, 'o1': 0.9},
            }
        }
    }


@absltest.skipIf(not _GENAI_INSTALLED, 'google-genai is not installed')
class GeminiDecisionLanguageModelTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # Imported here rather than at module level so that collecting this file
    # does not require the optional google-genai dependency.
    self.gemini_decision_model = importlib.import_module(
        'concordia.contrib.language_models.google.gemini_decision_model'
    )

  def test_sample_choice_is_one_decision_call(self):
    client = FakeDecisionsClient()
    model = self.gemini_decision_model.GeminiDecisionLanguageModel(
        client=client, mode='argmax'
    )
    idx, response, info = model.sample_choice('Pick.', ['a', 'b'])
    self.assertEqual((idx, response), (1, 'b'))
    self.assertAlmostEqual(info['p_1'], 0.9)
    self.assertLen(client.requests, 1)
    self.assertEqual(client.requests[0]['model'], 'models/gemini-decision-1')

  def test_default_client_uses_v1beta_api(self):
    # No autospec: `Client.decisions` is missing from the pinned OSS SDK.
    with mock.patch.object(
        self.gemini_decision_model.genai, 'Client'
    ) as mock_client:
      self.gemini_decision_model.make_decision_model(api_key='test-key')
    mock_client.assert_called_once_with(
        api_key='test-key', http_options={'api_version': 'v1beta'}
    )


if __name__ == '__main__':
  absltest.main()
