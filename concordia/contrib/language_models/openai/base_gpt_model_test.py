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

"""Tests for the shared OpenAI and Azure text model."""

import importlib
from unittest import mock

from concordia.utils import measurements
import pytest


@pytest.mark.parametrize('record', [False, True])
@pytest.mark.parametrize(
    ('content', 'expected'), [(None, ''), (' Hello ', ' Hello ')]
)
def test_sample_text_handles_nullable_content(content, expected, record):
  pytest.importorskip('openai')
  base_gpt_model = importlib.import_module(
      'concordia.contrib.language_models.openai.base_gpt_model'
  )
  client = mock.Mock()
  choice = mock.Mock()
  choice.message.content = content
  client.chat.completions.create.return_value.choices = [choice]
  stats = measurements.Measurements() if record else None
  model = base_gpt_model.BaseGPTModel(
      'test-model', client, measurements=stats, channel='test'
  )

  assert model.sample_text('Say hello.') == expected
  if stats is not None:
    assert stats.get_last_datum('test') == {'raw_text_length': len(expected)}
