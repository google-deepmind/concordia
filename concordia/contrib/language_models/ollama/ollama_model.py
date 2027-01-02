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

"""Ollama Language Model, a wrapper for models running on the local machine."""

from collections.abc import Collection, Sequence
import json
from typing import override, TypedDict

from concordia.language_model import language_model
from concordia.utils import measurements as measurements_lib
from concordia.utils import sampling
import ollama

_MAX_MULTIPLE_CHOICE_ATTEMPTS = 20
_DEFAULT_TEMPERATURE = 0.5
_DEFAULT_TERMINATORS = ()
_DEFAULT_SYSTEM_MESSAGE = (
    "Continue the user's sentences. Never repeat their starts. For example, "
    "when you see 'Bob is', you should continue the sentence after "
    "the word 'is'. Here are some more examples: 'Question: Is Jake a "
    "turtle?\nAnswer: Jake is ' should be completed as 'not a turtle.' and "
    "'Question: What is Priya doing right now?\nAnswer: Priya is currently ' "
    "should be completed as 'working on repairing the sink.'. Notice that "
    "it is OK to be creative with how you finish the user's sentences. The "
    'most important thing is to always continue in the same style as the user.'
)


class _ThinkingOptions(TypedDict, total=False):
  think: bool


class OllamaLanguageModel(language_model.LanguageModel):
  """Language Model that uses Ollama LLM models.

  Explicit sampling seeds are forwarded to the provider. They can help compare
  repeated prompts on one host/model, but do not guarantee reproducibility
  across provider versions, hardware, or concurrent inference.
  """

  def __init__(
      self,
      model_name: str,
      *,
      system_message: str = _DEFAULT_SYSTEM_MESSAGE,
      think: bool | None = None,
      measurements: measurements_lib.Measurements | None = None,
      channel: str = language_model.DEFAULT_STATS_CHANNEL,
  ) -> None:
    """Initializes the instance.

    Args:
        model_name: The language model to use. For more details, see
          https://github.com/ollama/ollama.
        system_message: System message to prefix to requests when prompting the
          model.
        think: Optional provider thinking control for supported Ollama models.
          None preserves the provider default and omits the request field.
          False can reduce response latency; it can also change answer quality.
          Reasoning traces are never returned as the sampled answer.
        measurements: The measurements object to log usage statistics to.
        channel: The channel to write the statistics to.
    """
    if think is not None and not isinstance(think, bool):
      raise ValueError('think must be a boolean or None')
    self._thinking_options: _ThinkingOptions = {}
    if think is not None:
      self._thinking_options['think'] = think
    self._model_name = model_name
    self._client = ollama.Client()
    self._system_message = system_message
    self._terminators = []

    self._measurements = measurements
    self._channel = channel

  @override
  def sample_text(
      self,
      prompt: str,
      *,
      max_tokens: int = language_model.DEFAULT_MAX_TOKENS,
      terminators: Collection[str] = _DEFAULT_TERMINATORS,
      temperature: float = _DEFAULT_TEMPERATURE,
      top_p: float = language_model.DEFAULT_TOP_P,
      top_k: int = language_model.DEFAULT_TOP_K,
      timeout: float = -1,
      seed: int | None = None,
  ) -> str:
    del max_tokens, timeout  # Unused.

    prompt_with_system_message = f'{self._system_message}\n\n{prompt}'

    terminators = self._terminators + list(terminators)

    response = self._client.generate(
        model=self._model_name,
        prompt=prompt_with_system_message,
        options={
            'stop': terminators,
            'temperature': temperature,
            'top_p': top_p,
            'top_k': top_k,
            **({'seed': seed} if seed is not None else {}),
        },
        keep_alive='10m',
        **self._thinking_options,
    )
    result = response['response']

    if self._measurements is not None:
      self._measurements.publish_datum(
          self._channel, {'raw_text_length': len(result)}
      )

    return result

  @override
  def sample_choice(
      self,
      prompt: str,
      responses: Sequence[str],
      *,
      seed: int | None = None,
  ) -> tuple[int, str, dict[str, float]]:
    prompt_with_system_message = f'{self._system_message}\n\n{prompt}'
    if not responses:
      raise ValueError('responses must not be empty')
    choice_schema = {
        'type': 'object',
        'properties': {
            'choice': {'type': 'string', 'enum': list(responses)},
        },
        'required': ['choice'],
        'additionalProperties': False,
    }
    sample = ''
    answer = ''
    for attempts in range(_MAX_MULTIPLE_CHOICE_ATTEMPTS):
      # Increase temperature after the first failed attempt.
      temperature = sampling.dynamically_adjust_temperature(
          attempts, _MAX_MULTIPLE_CHOICE_ATTEMPTS
      )

      response = self._client.generate(
          model=self._model_name,
          prompt=(
              f'{prompt_with_system_message}.\n'
              'Return a JSON object with a choice field containing exactly one '
              f'of these response values: {json.dumps(list(responses))}.'
          ),
          options={
              'stop': (),
              'temperature': temperature,
              **({'seed': seed} if seed is not None else {}),
          },
          format=choice_schema,
          keep_alive='10m',
          **self._thinking_options,
      )
      try:
        json_data_response = json.loads(response['response'])
      except json.JSONDecodeError:
        continue
      if not isinstance(json_data_response, dict):
        continue
      sample = json_data_response.get('choice')
      if not isinstance(sample, str):
        continue
      # Honour the LanguageModel contract for arbitrary response strings; retain
      # the shared letter extractor for older providers' decorated responses.
      # An exact match wins before any stripping, so that response values with
      # surrounding whitespace remain selectable.
      if sample not in responses:
        sample = sample.strip()
      answer = (
          sample
          if sample in responses
          else sampling.extract_choice_response(sample, responses=responses)
      )
      try:
        idx = responses.index(answer)
      except ValueError:
        continue
      else:
        if self._measurements is not None:
          self._measurements.publish_datum(
              self._channel, {'choices_calls': attempts}
          )
        debug = {}
        return idx, responses[idx], debug

    raise language_model.InvalidResponseError((
        f'Too many multiple choice attempts.\nLast attempt: {sample}, '
        + f'extracted: {answer}'
    ))
