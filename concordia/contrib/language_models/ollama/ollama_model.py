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

from collections.abc import Collection, Mapping, Sequence
import json
import math
import re
from typing import Any, override, TypedDict

from concordia.language_model import language_model
from concordia.utils import measurements as measurements_lib
from concordia.utils import sampling
import ollama

_MAX_MULTIPLE_CHOICE_ATTEMPTS = 20
_DEFAULT_TEMPERATURE = 0.5
_DEFAULT_TERMINATORS = ()
# The most alternatives that Ollama returns for each token.
_TOP_LOGPROBS = 20
# Probabilities are only returned if at most this share of them is unknown.
_MAX_UNKNOWN = 0.01
# A choice is answered with a JSON object, such as {"choice": "a"}.
_CHOICE_START = re.compile(r'"choice"\s*:\s*"')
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


def _choice_probabilities(
    tokens: Sequence[Mapping[str, Any]], responses: Sequence[str]
) -> dict[str, float]:
  """Returns how likely the model was to pick each response.

  The first token of the chosen response decides. Its alternatives show how
  likely the other responses were at this point. The probabilities of the
  responses are scaled to a sum of 1.

  Args:
    tokens: The tokens of the answer, with the log probabilities of the token
      and its most likely alternatives.
    responses: The responses that the model could pick.

  Returns:
    `p_<index>` for each response, or nothing if the tokens do not show it. This
    is the case if two responses start with the same token, if a response starts
    with a character that takes several tokens, or if a response that is not
    among the alternatives could still have been likely.
  """
  text = ''.join(token['token'] for token in tokens)
  starts = list(_CHOICE_START.finditer(text))
  if not starts:
    return {}
  # The last one, because a model that thinks may write a draft first.
  start = starts[-1]
  end = 0
  for token in tokens:
    end += len(token['token'])
    if end > start.end():
      break
  else:
    return {}
  before = text[start.start() : end - len(token['token'])]
  alternatives = token.get('top_logprobs') or ()
  if token['token'] not in [option['token'] for option in alternatives]:
    # Some characters, such as emoji, take several tokens. Ollama sends them as
    # one token with the alternatives of the last part.
    return {}

  values = [json.dumps(r, ensure_ascii=False)[1:] for r in responses]
  ascii_starts = all(r[:1].isascii() for r in responses)
  probabilities = [0.0] * len(responses)
  unknown = 0.0
  for option in alternatives:
    match = _CHOICE_START.search(before + option['token'])
    if not match:
      continue
    # A part of a character is sent as an empty text or as U+FFFD.
    value = match.string[match.end() :].rstrip('\ufffd')
    if not value and ascii_starts:
      continue
    indices = [
        i
        for i, v in enumerate(values)
        if v.startswith(value) or value.startswith(v)
    ]
    if len(indices) == 1:
      probabilities[indices[0]] += math.exp(option['logprob'])
    elif indices:
      unknown += math.exp(option['logprob'])
  if len(alternatives) >= _TOP_LOGPROBS:
    # What is not listed is at most as likely as the last alternative.
    last = math.exp(min(o['logprob'] for o in alternatives))
    unknown += last * probabilities.count(0.0)
  total = sum(probabilities)
  if not total or unknown > _MAX_UNKNOWN * total:
    return {}
  return {f'p_{i}': p / total for i, p in enumerate(probabilities)}


class _ThinkingOptions(TypedDict, total=False):
  think: bool


class OllamaLanguageModel(language_model.LanguageModel):
  """Language Model that uses Ollama LLM models.

  Explicit sampling seeds are forwarded to the provider. They can help compare
  repeated prompts on one host/model, but do not guarantee reproducibility
  across provider versions, hardware, or concurrent inference.

  The info of `sample_choice` has the probability of each response as
  `p_<index>`. These are the token probabilities of the model, whatever the
  temperature is. They are left out if they are not known, for example if two
  responses start with the same token or if the server does not send them.
  Ollama does since 0.12.11, for local models.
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
          logprobs=True,
          top_logprobs=_TOP_LOGPROBS,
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
          else sampling.extract_choice_response(sample)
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
        probabilities = _choice_probabilities(
            response.get('logprobs') or (), responses
        )
        return idx, responses[idx], probabilities

    raise language_model.InvalidResponseError((
        f'Too many multiple choice attempts.\nLast attempt: {sample}, '
        + f'extracted: {answer}'
    ))
