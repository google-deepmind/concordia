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

"""Decision models on the local machine (e.g. `nimble`) via Ollama.

Ollama serves open decision models that answer the same typed questions (noul /
choice / score) as the Gemini API Decisions endpoint. They run locally, without
an API key. See https://docs.ollama.com/capabilities/decision. As a Concordia
`LanguageModel`, `sample_choice` is a single decision call over the responses;
`sample_text` needs a separate generative `text_model`.

Needs Ollama 0.35 or later, `ollama` for Python 0.6.3 or later, and a decision
model, e.g. `ollama pull nimble`.

Example:

  model = OllamaDecisionLanguageModel(
      text_model=ollama_model.OllamaLanguageModel('gemma3:12b'))
  idx, response, info = model.sample_choice(prompt, ['yes', 'no'])

  # Typed questions:
  answers = model.decision_model.evaluate(
      'Alice skipped lunch to finish her report.',
      {'diligent': decision_model.Score('How diligent is Alice?',
                                        ['not at all', 'somewhat', 'very'])},
  )
  answers['diligent'].probabilities, answers['diligent'].score

The limits are tighter than those of the Gemini API. Ollama documents up to 26
options for a choice, 10 levels for a score, 64 questions in a call, and 64 KiB
of text. A prompt that is longer than the context of the model is an error. The
context has 8,192 tokens for `nimble` and 4,096 for `d3`. `laya` cuts a prompt
after 512 tokens, and with Ollama 0.40.25, `nemotron-3.5-decision` fails above
512.

The probabilities are not necessarily calibrated. The model pages of `nimble`
and `d3` advise to check them on your own data.
"""

from collections.abc import Mapping
from typing import Any

from concordia.language_model import decision_model
from concordia.language_model import language_model
import ollama

DEFAULT_MODEL_NAME = 'nimble'

# The two descriptions of a noul question have other names in Ollama.
_NOUL_CRITERIA = {'true_description': 'true', 'false_description': 'false'}


def _to_ollama(question: Mapping[str, Any]) -> Mapping[str, Any]:
  """Returns a question of the Gemini API schema in the schema of Ollama."""
  if question['type'] != 'noul' or 'criteria' not in question:
    return question
  criteria = {_NOUL_CRITERIA[k]: v for k, v in question['criteria'].items()}
  return {**question, 'criteria': criteria}


class OllamaDecisions:
  """A `decision_model.DecisionClient` that asks an Ollama server."""

  def __init__(self, client: ollama.Client | None = None):
    """Initializes the client.

    Args:
      client: The Ollama client. By default, it uses the server at OLLAMA_HOST.
    """
    self._client = ollama.Client() if client is None else client

  def create(
      self,
      *,
      model: str,
      input: str,  # pylint: disable=redefined-builtin
      questions: Mapping[str, Mapping[str, Any]],
  ) -> Any:
    """Answers questions in the schema of the Gemini API Decisions endpoint."""
    # `Client.systemone` needs ollama >= 0.6.3; OSS pins an older SDK.
    return self._client.systemone(  # pyrefly: ignore[missing-attribute]
        model=model,
        state=input,
        questions={key: _to_ollama(q) for key, q in questions.items()},
        keep_alive='10m',
    )


def make_decision_model(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    client: decision_model.DecisionClient | None = None,
) -> decision_model.DecisionModel:
  """Returns a `DecisionModel` backed by an Ollama server.

  Args:
    model_name: The name of the decision model in Ollama.
    client: Optional object with `create(*, model, input, questions)`; defaults
      to `OllamaDecisions()`.
  """
  return decision_model.DecisionModel(
      client or OllamaDecisions(), model=model_name
  )


class OllamaDecisionLanguageModel(decision_model.DecisionLanguageModel):
  """Concordia `LanguageModel` whose `sample_choice` is a local decision."""

  def __init__(
      self,
      model_name: str = DEFAULT_MODEL_NAME,
      *,
      text_model: language_model.LanguageModel | None = None,
      mode: str = 'sample',
      seed: int | None = None,
      client: decision_model.DecisionClient | None = None,
  ):
    """Initializes the model.

    Args:
      model_name: The name of the decision model in Ollama, e.g. 'nimble'.
      text_model: Optional generative model for `sample_text`.
      mode: 'sample' draws from the decision distribution; 'argmax' returns its
        mode.
      seed: Seed for unseeded `sample_choice` calls.
      client: Optional injected decisions client (e.g. a fake in tests).
    """
    super().__init__(
        make_decision_model(model_name, client=client),
        text_model,
        mode=mode,
        seed=seed,
    )
