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

"""Gemini decision models (e.g. `gemini-decision-1`) via the google-genai SDK.

Decision models answer typed questions (noul / choice / score) with calibrated
probability distributions in a single call, through the Gemini API Decisions
endpoint (`POST /v1beta/decisions`, `genai.Client().decisions.create`). As a
Concordia `LanguageModel`, `sample_choice` is a single decision call over the
responses; `sample_text` needs a separate generative `text_model`.

Example:

  model = GeminiDecisionLanguageModel(api_key=os.environ['GEMINI_API_KEY'])
  idx, response, info = model.sample_choice(prompt, ['yes', 'no'])

  # Typed questions:
  answers = model.decision_model.evaluate(
      'Alice skipped lunch to finish her report.',
      {'diligent': decision_model.Score('How diligent is Alice?',
                                        ['not at all', 'somewhat', 'very'])},
  )
  answers['diligent'].probabilities, answers['diligent'].score
"""

import os

from concordia.language_model import decision_model
from concordia.language_model import language_model
from google import genai

DEFAULT_MODEL_NAME = 'gemini-decision-1'


def _qualified(model_name: str) -> str:
  return (
      model_name
      if model_name.startswith('models/')
      else (f'models/{model_name}')
  )


def make_decision_model(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    api_key: str | None = None,
    client: decision_model.DecisionClient | None = None,
) -> decision_model.DecisionModel:
  """Returns a `DecisionModel` backed by the Gemini API.

  Args:
    model_name: Decision model name, with or without the `models/` prefix.
    api_key: Gemini API key. Defaults to the GEMINI_API_KEY or GOOGLE_API_KEY
      environment variable (resolved by the SDK).
    client: Optional object with `create(*, model, input, questions)`; defaults
      to `genai.Client(api_key=api_key, http_options={'api_version':
      'v1beta'}).decisions`.
  """
  if client is None:
    api_key = (
        api_key
        or os.environ.get('GEMINI_API_KEY')
        or os.environ.get('GOOGLE_API_KEY')
    )
    # The Decisions endpoint is v1beta-only; google-genai >= 3.0 defaults to v1.
    genai_client = genai.Client(
        api_key=api_key, http_options={'api_version': 'v1beta'}
    )
    # `Client.decisions` needs google-genai >= 3.2.0; OSS pins an older SDK.
    client = genai_client.decisions  # pyrefly: ignore[missing-attribute]
  return decision_model.DecisionModel(client, model=_qualified(model_name))


class GeminiDecisionLanguageModel(decision_model.DecisionLanguageModel):
  """Concordia `LanguageModel` whose `sample_choice` is a Gemini decision."""

  def __init__(
      self,
      model_name: str = DEFAULT_MODEL_NAME,
      *,
      api_key: str | None = None,
      text_model: language_model.LanguageModel | None = None,
      mode: str = 'sample',
      seed: int | None = None,
      client: decision_model.DecisionClient | None = None,
  ):
    """Initializes the model.

    Args:
      model_name: Decision model name, e.g. 'gemini-decision-1'.
      api_key: Gemini API key (default: GEMINI_API_KEY / GOOGLE_API_KEY).
      text_model: Optional generative model for `sample_text`.
      mode: 'sample' draws from the decision distribution; 'argmax' returns its
        mode.
      seed: Seed for unseeded `sample_choice` calls.
      client: Optional injected decisions client (e.g. a fake in tests).
    """
    super().__init__(
        make_decision_model(model_name, api_key=api_key, client=client),
        text_model,
        mode=mode,
        seed=seed,
    )
