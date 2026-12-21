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

"""IPIP 50-item Big-Five Factor Markers questionnaire.

Items, keying and response scale are from the International Personality Item
Pool (IPIP), "Administering IPIP Measures, with a 50-item Sample
Questionnaire": https://ipip.ori.org/New_IPIP-50-item-scale.htm

Rights: IPIP items are in the public domain. The IPIP website states that the
items and scales may be used freely for any purpose without permission or
fee (https://ipip.ori.org/). Reference: Goldberg, L. R. (1992). The development
of markers for the Big-Five factor structure. Psychological Assessment, 4,
26-42.

Each item is rated on a 5-point accuracy scale. Positively keyed items score
1-5 and negatively keyed items 5-1; a scale score is the mean keyed item score
over the scale's 10 items. Here answers are stored as 0-based indices (0-4),
following `base_questionnaire`, so scale means lie in [0, 4].
"""

from typing import Any, Dict, List

from concordia.contrib.data.questionnaires import base_questionnaire
import numpy as np
import pandas as pd

Question = base_questionnaire.Question

ACCURACY_SCALE = [
    "Very Inaccurate",
    "Moderately Inaccurate",
    "Neither Accurate Nor Inaccurate",
    "Moderately Accurate",
    "Very Accurate",
]

# Adapted from the IPIP administration instructions.
INSTRUCTIONS_IPIP = (
    "Describe {player_name} as they generally are now, not as they wish to be"
    " in the future. Describe {player_name} as they honestly see themselves,"
    " in relation to other people they know of roughly the same age."
)

PREPROMPT_IPIP = (
    "How accurately does the following statement describe {player_name}? "
)

IPIP_DIMENSIONS = [
    "extraversion",
    "agreeableness",
    "conscientiousness",
    "emotional_stability",
    "intellect",
]

QUESTIONS = [
    # Item 1 (E+).
    Question(
        statement="Am the life of the party.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 2 (A-).
    Question(
        statement="Feel little concern for others.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 3 (C+).
    Question(
        statement="Am always prepared.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 4 (ES-).
    Question(
        statement="Get stressed out easily.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 5 (I+).
    Question(
        statement="Have a rich vocabulary.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 6 (E-).
    Question(
        statement="Don't talk a lot.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 7 (A+).
    Question(
        statement="Am interested in people.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 8 (C-).
    Question(
        statement="Leave my belongings around.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 9 (ES+).
    Question(
        statement="Am relaxed most of the time.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 10 (I-).
    Question(
        statement="Have difficulty understanding abstract ideas.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 11 (E+).
    Question(
        statement="Feel comfortable around people.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 12 (A-).
    Question(
        statement="Insult people.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 13 (C+).
    Question(
        statement="Pay attention to details.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 14 (ES-).
    Question(
        statement="Worry about things.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 15 (I+).
    Question(
        statement="Have a vivid imagination.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 16 (E-).
    Question(
        statement="Keep in the background.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 17 (A+).
    Question(
        statement="Sympathize with others' feelings.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 18 (C-).
    Question(
        statement="Make a mess of things.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 19 (ES+).
    Question(
        statement="Seldom feel blue.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 20 (I-).
    Question(
        statement="Am not interested in abstract ideas.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 21 (E+).
    Question(
        statement="Start conversations.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 22 (A-).
    Question(
        statement="Am not interested in other people's problems.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 23 (C+).
    Question(
        statement="Get chores done right away.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 24 (ES-).
    Question(
        statement="Am easily disturbed.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 25 (I+).
    Question(
        statement="Have excellent ideas.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 26 (E-).
    Question(
        statement="Have little to say.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 27 (A+).
    Question(
        statement="Have a soft heart.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 28 (C-).
    Question(
        statement="Often forget to put things back in their proper place.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 29 (ES-).
    Question(
        statement="Get upset easily.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 30 (I-).
    Question(
        statement="Do not have a good imagination.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 31 (E+).
    Question(
        statement="Talk to a lot of different people at parties.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 32 (A-).
    Question(
        statement="Am not really interested in others.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 33 (C+).
    Question(
        statement="Like order.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 34 (ES-).
    Question(
        statement="Change my mood a lot.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 35 (I+).
    Question(
        statement="Am quick to understand things.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 36 (E-).
    Question(
        statement="Don't like to draw attention to myself.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 37 (A+).
    Question(
        statement="Take time out for others.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 38 (C-).
    Question(
        statement="Shirk my duties.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 39 (ES-).
    Question(
        statement="Have frequent mood swings.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 40 (I+).
    Question(
        statement="Use difficult words.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 41 (E+).
    Question(
        statement="Don't mind being the center of attention.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 42 (A+).
    Question(
        statement="Feel others' emotions.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 43 (C+).
    Question(
        statement="Follow a schedule.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 44 (ES-).
    Question(
        statement="Get irritated easily.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 45 (I+).
    Question(
        statement="Spend time reflecting on things.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 46 (E-).
    Question(
        statement="Am quiet around strangers.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="extraversion",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 47 (A+).
    Question(
        statement="Make people feel at ease.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="agreeableness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 48 (C+).
    Question(
        statement="Am exacting in my work.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="conscientiousness",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 49 (ES-).
    Question(
        statement="Often feel blue.",
        choices=ACCURACY_SCALE,
        ascending_scale=False,
        dimension="emotional_stability",
        preprompt=PREPROMPT_IPIP,
    ),
    # Item 50 (I+).
    Question(
        statement="Am full of ideas.",
        choices=ACCURACY_SCALE,
        ascending_scale=True,
        dimension="intellect",
        preprompt=PREPROMPT_IPIP,
    ),
]


class IPIPBigFive50Questionnaire(base_questionnaire.QuestionnaireBase):
  """IPIP 50-item Big-Five Factor Markers."""

  def __init__(self):
    super().__init__(
        name="IPIP_Big_Five_50",
        description=(
            "The public-domain IPIP 50-item Big-Five Factor Markers"
            " (extraversion, agreeableness, conscientiousness, emotional"
            " stability, intellect)."
        ),
        questionnaire_type="multiple_choice",
        observation_preprompt="{player_name} is taking a questionnaire.",
        questions=QUESTIONS,
        dimensions=IPIP_DIMENSIONS,
        context=INSTRUCTIONS_IPIP,
    )

  def aggregate_results(
      self, player_answers: Dict[str, Dict[str, Any]]
  ) -> Dict[str, Any]:
    """Mean keyed item score (0-4) per Big-Five dimension."""
    dimension_values: Dict[str, List[float]] = {}
    for question_data in player_answers.values():
      value = question_data["value"]
      if isinstance(value, (int, float)):
        dimension_values.setdefault(question_data["dimension"], []).append(
            float(value)
        )
    return {
        dim: float(np.mean(values)) for dim, values in dimension_values.items()
    }

  def get_dimension_ranges(self) -> Dict[str, tuple[float, float]]:
    """Returns the ranges for each dimension."""
    return {dim: (0.0, 4.0) for dim in IPIP_DIMENSIONS}

  def plot_results(
      self,
      results_df: pd.DataFrame,
      label_column: str | None = None,
      kwargs: dict[str, Any] | None = None,
  ) -> None:
    """Not implemented for this questionnaire."""
    pass
