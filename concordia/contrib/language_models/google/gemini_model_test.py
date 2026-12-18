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

"""Tests for GeminiModel choice sampling behavior."""

import importlib
import types
from unittest import mock

from concordia.language_model import language_model
import pytest

_TWO_LETTER_WORDS = ('no', 'ok', 'an', 'be', 'ça')
_VALID_CHOICE_FORMS = ('a)', 'a.', 'a')


@pytest.fixture(name='gemini_mod')
def _gemini_mod_fixture():
  pytest.importorskip('google.genai')
  return importlib.import_module(
      'concordia.contrib.language_models.google.gemini_model'
  )


def _response(reply: str):
  return types.SimpleNamespace(
      candidates=[
          types.SimpleNamespace(
              content=types.SimpleNamespace(
                  parts=[types.SimpleNamespace(text=reply)]
              )
          )
      ]
  )


def _model_with_replies(gemini_mod, replies: list[str]):
  client = mock.Mock()
  chat = client.chats.create.return_value
  chat.send_message.side_effect = [_response(reply) for reply in replies]
  with mock.patch.object(gemini_mod.genai, 'Client', return_value=client):
    model = gemini_mod.GeminiModel(api_key='fixture')
  return model, chat


def _assert_sample_choice_rejected(
    gemini_mod, reply: str, responses: list[str]
) -> None:
  attempts = gemini_mod.MAX_MULTIPLE_CHOICE_ATTEMPTS
  model, chat = _model_with_replies(gemini_mod, [reply] * attempts)

  with pytest.raises(language_model.InvalidResponseError):
    model.sample_choice('Choose one.', responses)

  assert chat.send_message.call_count == attempts


@pytest.mark.parametrize('reply', _TWO_LETTER_WORDS)
@pytest.mark.parametrize('first_char_valid', [False, True])
def test_two_letter_word_rejected_by_sample_choice(
    gemini_mod, reply, first_char_valid
):
  responses = [reply[0], 'z'] if first_char_valid else ['x', 'y']
  _assert_sample_choice_rejected(gemini_mod, reply, responses)


@pytest.mark.parametrize('reply', _TWO_LETTER_WORDS)
def test_two_letter_word_with_valid_first_char_retries_to_valid_choice(
    gemini_mod, reply
):
  responses = [reply[0], 'z']
  model, chat = _model_with_replies(gemini_mod, [reply, 'z)'])

  result = model.sample_choice('Choose one.', responses)

  assert result == (1, 'z', {})
  assert chat.send_message.call_count == 2


@pytest.mark.parametrize('reply', _VALID_CHOICE_FORMS)
def test_valid_choice_forms_accepted_without_retry(gemini_mod, reply):
  model, chat = _model_with_replies(gemini_mod, [reply])

  result = model.sample_choice('Choose one.', ['a', 'b'])

  assert result == (0, 'a', {})
  assert chat.send_message.call_count == 1


@pytest.mark.parametrize('reply', _VALID_CHOICE_FORMS)
def test_valid_choice_forms_rejected_when_label_absent(gemini_mod, reply):
  _assert_sample_choice_rejected(gemini_mod, reply, ['x', 'y'])
