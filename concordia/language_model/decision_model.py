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

"""Decision models: calibrated answers to typed questions in a single call.

A decision model answers structured questions about a shared input instead of
generating free text. Every answer is a calibrated probability distribution
over a closed set of outcomes, which is what surveys, questionnaires and
multiple-choice actions need. This module speaks the request / response schema
of the Gemini API Decisions endpoint (`POST /v1beta/decisions`, exposed by the
`google-genai` SDK as `genai.Client().decisions.create(...)`), served by models
such as `gemini-decision-1`.

Three question types are supported:

  * `Noul`: P(statement about the input is true).
  * `Choice`: categorical distribution over 2-255 named options.
  * `Score`: distribution over 2-255 ordered rubric levels, and its expectation.

`DecisionModel` evaluates a batch of questions against one input.
`DecisionLanguageModel` adapts a `DecisionModel` to Concordia's
`LanguageModel` interface: `sample_choice` is one `Choice` question over the
responses (no decoding, no answer parsing, no retries), and `sample_text` is
delegated to an optional generative `LanguageModel`.

This module has no SDK dependency. The client is any object with a
`create(*, model, input, questions)` method returning the decision response,
either as a JSON-like mapping or as an SDK response object. In particular
`genai.Client(api_key=...).decisions` can be passed directly; see
`concordia.contrib.language_models.google.gemini_decision_model` for a
ready-made wrapper. Tests can pass a fake client.

All failures are loud: a client error, a blocked prompt or an answer that
breaks the question's contract raises `DecisionError`. Nothing is substituted.
"""

from collections.abc import Collection, Mapping, Sequence
import dataclasses
import math
import random
import re
import threading
from typing import Any, Protocol, override

from concordia.language_model import language_model

GEMINI_DECISION_1 = 'models/gemini-decision-1'
# Placeholder sent when the caller's input is empty.
EMPTY_INPUT = '(no context)'
MAX_OPTIONS = 255
MAX_LEVELS = 255

_KEY_RE = re.compile(r'[A-Za-z0-9_-]{1,64}')
_CONTROL_RE = re.compile(r'[\x00-\x1f\x7f]')


class DecisionError(RuntimeError):
  """A decision call failed, was blocked, or broke the answer contract."""


# ---------------------------------------------------------------------------
# Questions.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Noul:
  """Probability that a statement about the input is true.

  Attributes:
    instructions: The statement or question evaluated against the input.
    true_description: Optional criteria for the `true` outcome.
    false_description: Optional criteria for the `false` outcome.
  """

  instructions: str
  true_description: str = ''
  false_description: str = ''


def _check_option_id(option_id: str) -> None:
  if (
      not option_id
      or option_id != option_id.strip()
      or _CONTROL_RE.search(option_id)
  ):
    raise ValueError(
        f'Invalid option id {option_id!r}: option ids must be non-empty, with'
        ' no control characters or leading/trailing whitespace.'
    )


@dataclasses.dataclass(frozen=True)
class Choice:
  """Single-select categorical question over mutually exclusive options.

  Attributes:
    instructions: The question evaluated against the input.
    options: Option id -> description (the description may be empty).
  """

  instructions: str
  options: Mapping[str, str]

  def __post_init__(self):
    n = len(self.options)
    if not 2 <= n <= MAX_OPTIONS:
      raise ValueError(f'Choice needs 2..{MAX_OPTIONS} options, got {n}.')
    for option_id in self.options:
      _check_option_id(option_id)


@dataclasses.dataclass(frozen=True)
class Score:
  """Rubric question over ordered levels, lowest first.

  Level `i` has numeric value `i` and description `levels[i]`.

  Attributes:
    instructions: The question evaluated against the input.
    levels: Non-empty rubric descriptions, lowest level first.
  """

  instructions: str
  levels: Sequence[str]

  def __post_init__(self):
    n = len(self.levels)
    if not 2 <= n <= MAX_LEVELS:
      raise ValueError(f'Score needs 2..{MAX_LEVELS} levels, got {n}.')
    if not all(level.strip() for level in self.levels):
      raise ValueError('Score levels must be non-empty.')


Question = Noul | Choice | Score


# ---------------------------------------------------------------------------
# Answers.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Answer:
  """One calibrated answer.

  Attributes:
    kind: 'noul', 'choice' or 'score'.
    probabilities: noul: {'true': p, 'false': 1 - p}; choice: option id -> p;
      score: str(level index) -> p. Always normalised to sum to 1.
    choice: The most likely key of `probabilities`.
    probability: noul only: P(true).
    score: score only: expected level index, sum_k k * p_k.
  """

  kind: str
  probabilities: Mapping[str, float]
  choice: str
  probability: float | None = None
  score: float | None = None

  def sample(self, rng: random.Random) -> str:
    """Draws one key of `probabilities` from the distribution."""
    keys = list(self.probabilities)
    return rng.choices(keys, weights=[self.probabilities[k] for k in keys])[0]


def _normalise(probabilities: Mapping[str, float]) -> dict[str, float]:
  if any(not math.isfinite(v) or v < 0.0 for v in probabilities.values()):
    raise DecisionError(f'Unnormalisable distribution: {dict(probabilities)}.')
  total = sum(probabilities.values())
  if not total > 0 or not math.isfinite(total):
    raise DecisionError(f'Unnormalisable distribution: {dict(probabilities)}.')
  return {k: v / total for k, v in probabilities.items()}


def _field(obj: Any, name: str) -> Any:
  """Reads `name` from a mapping or an attribute of an SDK object."""
  if obj is None:
    return None
  if isinstance(obj, Mapping):
    return obj.get(name)
  return getattr(obj, name, None)


def _float_map(obj: Any) -> dict[str, float]:
  if obj is None:
    return {}
  if not isinstance(obj, Mapping):
    raise DecisionError(f'Expected a probability mapping, got {obj!r}.')
  return {str(k): float(v) for k, v in obj.items()}


def parse_answer(question: Question, raw: Any) -> Answer:
  """Validates one raw API answer against its question.

  Args:
    question: The question that was asked.
    raw: The answer, as a mapping or an SDK answer object, in the Decisions API
      schema (`type` plus `noul`, or `choice`/`probabilities`, or
      `score`/`probabilities`).

  Returns:
    The validated answer.

  Raises:
    DecisionError: If the answer is missing, of the wrong type, or does not
      match the question's options or levels.
  """
  kind = _field(raw, 'type')
  if isinstance(question, Noul):
    noul = _field(raw, 'noul')
    if kind != 'noul' or noul is None or not 0.0 <= float(noul) <= 1.0:
      raise DecisionError(f'Invalid noul answer: {raw!r}.')
    p = float(noul)
    return Answer(
        kind='noul',
        probabilities={'true': p, 'false': 1.0 - p},
        choice='true' if p >= 0.5 else 'false',
        probability=p,
    )
  probabilities = _float_map(_field(raw, 'probabilities'))
  if isinstance(question, Choice):
    if kind != 'choice':
      raise DecisionError(f'Expected a choice answer, got {raw!r}.')
    missing = set(question.options) - set(probabilities)
    extra = set(probabilities) - set(question.options)
    if missing or extra:
      raise DecisionError(
          f'Choice answer keys mismatch: missing={sorted(missing)},'
          f' extra={sorted(extra)}.'
      )
    probs = _normalise(probabilities)
    return Answer(
        kind='choice',
        probabilities=probs,
        choice=max(probs, key=lambda k: probs[k]),
    )
  # Score.
  if kind != 'score':
    raise DecisionError(f'Expected a score answer, got {raw!r}.')
  want = {str(i) for i in range(len(question.levels))}
  if set(probabilities) != want:
    raise DecisionError(
        f'Score answer levels {sorted(probabilities)} != {sorted(want)}.'
    )
  probs = _normalise(probabilities)
  return Answer(
      kind='score',
      probabilities=probs,
      choice=max(probs, key=lambda k: probs[k]),
      # Recomputed from the normalised distribution; the API's `score` field is
      # the same expectation.
      score=sum(int(k) * v for k, v in probs.items()),
  )


# ---------------------------------------------------------------------------
# Decision model.
# ---------------------------------------------------------------------------


class DecisionClient(Protocol):
  """Anything that can create a decision, e.g. `genai.Client().decisions`."""

  def create(
      self,
      *,
      model: str,
      input: str,  # pylint: disable=redefined-builtin
      questions: Mapping[str, Mapping[str, Any]],
  ) -> Any:
    ...


def question_to_request(question: Question, key: str) -> dict[str, Any]:
  """Returns the Decisions API request form of `question`."""
  instructions = question.instructions.strip() or key
  if isinstance(question, Noul):
    request: dict[str, Any] = {'type': 'noul', 'instructions': instructions}
    criteria = {}
    if question.true_description:
      criteria['true_description'] = question.true_description
    if question.false_description:
      criteria['false_description'] = question.false_description
    if criteria:
      request['criteria'] = criteria
    return request
  if isinstance(question, Choice):
    return {
        'type': 'choice',
        'instructions': instructions,
        'criteria': dict(question.options),
    }
  return {
      'type': 'score',
      'instructions': instructions,
      'criteria': list(question.levels),
  }


def _wire_keys(keys: Collection[str]) -> dict[str, str]:
  """Caller key -> a conservative question identifier for the request."""
  if all(_KEY_RE.fullmatch(k) for k in keys):
    return {k: k for k in keys}
  return {k: f'q_{i}' for i, k in enumerate(keys)}


class DecisionModel:
  """Evaluates typed questions about one input in a single call."""

  def __init__(self, client: DecisionClient, model: str = GEMINI_DECISION_1):
    """Initializes the decision model.

    Args:
      client: Object with `create(*, model, input, questions)`, e.g.
        `genai.Client(api_key=...).decisions` or a fake in tests.
      model: Decision model name, `models/{model}`.
    """
    self._client = client
    self._model = model

  @property
  def name(self) -> str:
    return self._model

  def build_request(
      self, state: str, questions: Mapping[str, Question]
  ) -> tuple[dict[str, Any], dict[str, str]]:
    """Returns the request kwargs and a request key -> caller key map."""
    if not questions:
      raise ValueError('At least one question is required.')
    to_wire = _wire_keys(list(questions))
    request = {
        'model': self._model,
        'input': state if state.strip() else EMPTY_INPUT,
        'questions': {
            to_wire[key]: question_to_request(q, key)
            for key, q in questions.items()
        },
    }
    return request, {w: k for k, w in to_wire.items()}

  def evaluate(
      self, state: str, questions: Mapping[str, Question]
  ) -> dict[str, Answer]:
    """Answers every question about `state`.

    Args:
      state: The shared input (context) the questions are about.
      questions: Caller key -> question.

    Returns:
      Caller key -> validated answer.

    Raises:
      DecisionError: If the call fails, the prompt is blocked, or any answer is
        missing or invalid.
    """
    request, from_wire = self.build_request(state, questions)
    try:
      response = self._client.create(**request)
    except Exception as e:  # pylint: disable=broad-exception-caught
      raise DecisionError(f'{self._model} create decision failed: {e}') from e
    feedback = _field(response, 'prompt_feedback')
    block_reason = _field(feedback, 'block_reason')
    if block_reason:
      message = _field(feedback, 'block_reason_message') or block_reason
      raise DecisionError(f'{self._model} blocked the input: {message}')
    answers = _field(response, 'answers') or {}
    out = {}
    for wire_key, raw in answers.items():
      key = from_wire.get(wire_key)
      if key is None:
        raise DecisionError(
            f'{self._model}: answer for unknown question {wire_key!r}.'
        )
      out[key] = parse_answer(questions[key], raw)
    missing = set(questions) - set(out)
    if missing:
      raise DecisionError(f'{self._model}: no answer for {sorted(missing)}.')
    return out


# ---------------------------------------------------------------------------
# Concordia LanguageModel.
# ---------------------------------------------------------------------------


class DecisionLanguageModel(language_model.LanguageModel):
  """`sample_choice` via a decision model; `sample_text` via a text model.

  `sample_choice` asks a single `Choice` question whose options are the
  responses. With `mode='sample'` the response is drawn from the model's
  distribution (seeded when a seed is given), so a population of agents
  reproduces the distribution instead of all collapsing to its mode; with
  `mode='argmax'` the most likely response is returned. The distribution is
  returned in the info mapping as `p_<index>`.
  """

  def __init__(
      self,
      decision_model: DecisionModel,
      text_model: language_model.LanguageModel | None = None,
      *,
      mode: str = 'sample',
      seed: int | None = None,
      choice_instructions: str = (
          'Which option is the answer to the question above?'
      ),
  ):
    """Initializes the language model.

    Args:
      decision_model: The decision model answering `sample_choice`.
      text_model: Optional generative model for `sample_text`. Without it,
        `sample_text` raises, since decision models cannot generate text.
      mode: 'sample' or 'argmax'.
      seed: Seed for the internal random generator used when `sample_choice` is
        called without a seed.
      choice_instructions: Instructions for the choice question; the prompt is
        sent as the decision input.
    """
    if mode not in ('sample', 'argmax'):
      raise ValueError(f'mode must be sample or argmax, got {mode!r}.')
    self._decision_model = decision_model
    self._text_model = text_model
    self._mode = mode
    self._choice_instructions = choice_instructions
    self._rng = random.Random(seed)
    self._rng_lock = threading.Lock()

  @property
  def decision_model(self) -> DecisionModel:
    return self._decision_model

  @override
  def sample_text(
      self,
      prompt: str,
      *,
      max_tokens: int = language_model.DEFAULT_MAX_TOKENS,
      terminators: Collection[str] = language_model.DEFAULT_TERMINATORS,
      temperature: float = language_model.DEFAULT_TEMPERATURE,
      top_p: float = language_model.DEFAULT_TOP_P,
      top_k: int = language_model.DEFAULT_TOP_K,
      timeout: float = language_model.DEFAULT_TIMEOUT_SECONDS,
      seed: int | None = None,
  ) -> str:
    if self._text_model is None:
      raise DecisionError(
          'DecisionLanguageModel has no text_model; decision models cannot'
          ' generate free text.'
      )
    return self._text_model.sample_text(
        prompt,
        max_tokens=max_tokens,
        terminators=terminators,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        timeout=timeout,
        seed=seed,
    )

  def choice_distribution(
      self, prompt: str, responses: Sequence[str]
  ) -> Answer:
    """The model's distribution over `responses` (keys 'o0', 'o1', ...)."""
    question = Choice(
        instructions=self._choice_instructions,
        options={f'o{i}': r for i, r in enumerate(responses)},
    )
    return self._decision_model.evaluate(prompt, {'answer': question})['answer']

  @override
  def sample_choice(
      self,
      prompt: str,
      responses: Sequence[str],
      *,
      seed: int | None = None,
  ) -> tuple[int, str, Mapping[str, Any]]:
    if not responses:
      raise ValueError('sample_choice needs at least one response.')
    if len(responses) == 1:
      return 0, responses[0], {'p_0': 1.0}
    answer = self.choice_distribution(prompt, responses)
    if self._mode == 'argmax':
      key = answer.choice
    elif seed is not None:
      key = answer.sample(random.Random(seed))
    else:
      with self._rng_lock:
        key = answer.sample(self._rng)
    idx = int(key[1:])
    info: dict[str, Any] = {
        f'p_{i}': answer.probabilities[f'o{i}'] for i in range(len(responses))
    }
    info['decision_model'] = self._decision_model.name
    return idx, responses[idx], info
