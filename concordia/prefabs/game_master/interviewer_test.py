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

"""Tests for the interviewer game master prefab."""

import json
import os
import tempfile

from absl.testing import absltest
from concordia.contrib.data.questionnaires import base_questionnaire
from concordia.language_model import no_language_model
from concordia.prefabs.entity import minimal
from concordia.prefabs.game_master import formative_memories_initializer
from concordia.prefabs.game_master import interviewer
from concordia.prefabs.simulation import questionnaire_simulation
from concordia.typing import prefab as prefab_lib
import numpy as np

_PLAYERS = ('Alice', 'Bob')


class _ChoiceQuestionnaire(base_questionnaire.QuestionnaireBase):
  """Minimal multiple-choice questionnaire for tests."""

  def aggregate_results(self, player_answers):
    return self._default_aggregate_results(player_answers)

  def plot_results(self, results_df, label_column=None, kwargs=None):
    pass

  def get_dimension_ranges(self):
    return {'mood': (0, 1), 'sleep': (0, 1)}


def _make_questionnaire():
  return _ChoiceQuestionnaire(
      name='mood',
      description='Mood survey',
      questionnaire_type='multiple_choice',
      observation_preprompt='Answer the question.',
      dimensions=['mood', 'sleep'],
      questions=[
          base_questionnaire.Question(
              statement='How does {player_name} feel?',
              dimension='mood',
              choices=['good', 'bad'],
              ascending_scale=False,
          ),
          base_questionnaire.Question(
              statement='How did {player_name} sleep?',
              dimension='sleep',
              choices=['badly', 'well'],
              ascending_scale=True,
          ),
      ],
  )


def _build_simulation(players=_PLAYERS):
  config = prefab_lib.Config(
      default_premise='',
      prefabs={
          'minimal__Entity': minimal.Entity(),
          'interviewer__GameMaster': interviewer.GameMaster(),
      },
      instances=[
          prefab_lib.InstanceConfig(
              prefab='minimal__Entity',
              role=prefab_lib.Role.ENTITY,
              params={'name': name},
          )
          for name in players
      ]
      + [
          prefab_lib.InstanceConfig(
              prefab='interviewer__GameMaster',
              role=prefab_lib.Role.GAME_MASTER,
              params={
                  'name': 'interviewer',
                  'player_names': list(players),
                  'questionnaires': [_make_questionnaire()],
              },
          )
      ],
  )
  return questionnaire_simulation.QuestionnaireSimulation(
      config=config,
      model=no_language_model.NoLanguageModel(),
      embedder=lambda _: np.ones(3),
  )


class InterviewerTest(absltest.TestCase):

  def test_play_writes_a_checkpoint_that_can_be_restored(self):
    """Non-JSON prefab params are skipped on save and recovered on restore."""
    with tempfile.TemporaryDirectory() as path:
      simulation = _build_simulation(_PLAYERS)

      simulation.play(checkpoint_path=path)
      original = simulation.game_masters[0].get_component(
          'questionnaire'
      ).get_answers()

      files = sorted(f for f in os.listdir(path) if f.endswith('.json'))
      self.assertNotEmpty(files)
      with open(os.path.join(path, files[-1]), encoding='utf-8') as f:
        checkpoint = json.load(f)
      gm_state = checkpoint['game_masters']['interviewer']
      self.assertNotIn('questionnaires', gm_state['entity_params'])
      self.assertEqual(
          gm_state['entity_params']['player_names'], list(_PLAYERS)
      )

      restored = _build_simulation(_PLAYERS)
      restored.load_from_checkpoint(checkpoint)
      answers = restored.game_masters[0].get_component(
          'questionnaire'
      ).get_answers()
      # Asynchronous.run_loop checkpoints from entities[0] (_PLAYERS[0]), so
      # _PLAYERS[0] is guaranteed to have answers in the final checkpoint while
      # other players may have fewer (or zero) depending on thread scheduling.
      self.assertIn('mood', answers[_PLAYERS[0]])
      self.assertNotEmpty(answers[_PLAYERS[0]]['mood'])
      for name in _PLAYERS:
        for question_id, answer in answers[name].get('mood', {}).items():
          self.assertEqual(original[name]['mood'][question_id], answer)

  def test_load_from_checkpoint_rebuilds_missing_game_master_from_config(self):
    """Restoring a missing GM recovers non-JSON params from config.instances."""
    with tempfile.TemporaryDirectory() as path:
      simulation = _build_simulation(_PLAYERS)
      simulation.play(checkpoint_path=path)
      original = simulation.game_masters[0].get_component(
          'questionnaire'
      ).get_answers()

      files = sorted(f for f in os.listdir(path) if f.endswith('.json'))
      with open(os.path.join(path, files[-1]), encoding='utf-8') as f:
        checkpoint = json.load(f)

      restored = _build_simulation(_PLAYERS)
      restored.game_masters.clear()
      restored.load_from_checkpoint(checkpoint)

      self.assertLen(restored.game_masters, 1)
      answers = restored.game_masters[0].get_component(
          'questionnaire'
      ).get_answers()
      self.assertIn('mood', answers[_PLAYERS[0]])
      self.assertNotEmpty(answers[_PLAYERS[0]]['mood'])
      for name in _PLAYERS:
        for question_id, answer in answers[name].get('mood', {}).items():
          self.assertEqual(original[name]['mood'][question_id], answer)

  def test_json_safe_params_omits_nested_mapping_with_non_json_values(self):
    """Nested mappings with non-JSON values are omitted from saved params."""
    params = {
        'name': 'Alice',
        'nested_json': {'a': 1, 'b': ['x', 'y']},
        'extra_components': {'custom': object()},
        'questionnaires': [_make_questionnaire()],
    }
    safe = questionnaire_simulation._json_safe_params(params)
    self.assertEqual(
        safe,
        {'name': 'Alice', 'nested_json': {'a': 1, 'b': ['x', 'y']}},
    )

  def test_questionnaire_simulation_collects_and_scores_every_answer(self):
    simulation = _build_simulation(_PLAYERS)

    simulation.play()

    questionnaire_comp = simulation.game_masters[0].get_component(
        'questionnaire'
    )
    answers = questionnaire_comp.get_answers()
    for name in _PLAYERS:
      self.assertIn('mood', answers[name])
      player_q_answers = answers[name]['mood']
      self.assertCountEqual(player_q_answers.keys(), ['mood_0', 'mood_1'])
      self.assertEqual(
          player_q_answers['mood_0']['statement'],
          'How does {player_name} feel?',
      )
      self.assertIn(player_q_answers['mood_0']['text'], ('good', 'bad'))
      expected_mood_val = (
          1 if player_q_answers['mood_0']['text'] == 'good' else 0
      )
      self.assertEqual(player_q_answers['mood_0']['value'], expected_mood_val)

      self.assertEqual(
          player_q_answers['mood_1']['statement'],
          'How did {player_name} sleep?',
      )
      self.assertIn(player_q_answers['mood_1']['text'], ('badly', 'well'))
      expected_sleep_val = (
          1 if player_q_answers['mood_1']['text'] == 'well' else 0
      )
      self.assertEqual(player_q_answers['mood_1']['value'], expected_sleep_val)

    results_df = questionnaire_comp.get_questionnaires_results()
    self.assertIsNotNone(results_df)
    self.assertEqual(list(results_df.index), list(_PLAYERS))
    self.assertCountEqual(list(results_df.columns), ['mood', 'sleep'])

  def test_overlapping_player_names_do_not_collide(self):
    players = ('Ann', 'Ann Marie')
    simulation = _build_simulation(players)

    simulation.play()

    answers = (
        simulation.game_masters[0].get_component('questionnaire').get_answers()
    )
    for name in players:
      self.assertCountEqual(answers[name]['mood'].keys(), ['mood_0', 'mood_1'])

  def test_stays_the_game_master_after_an_initializer(self):
    next_game_master_questions = []

    class _Model(no_language_model.NoLanguageModel):

      def sample_choice(self, prompt, responses, **kwargs):
        if 'Which rule set should we use for the next step?' in prompt:
          next_game_master_questions.append(prompt)
        return super().sample_choice(prompt, responses, **kwargs)

    config = prefab_lib.Config(
        default_premise='',
        prefabs={
            'minimal__Entity': minimal.Entity(),
            'formative_memories_initializer__GameMaster': (
                formative_memories_initializer.GameMaster()
            ),
            'interviewer__GameMaster': interviewer.GameMaster(),
        },
        instances=[
            prefab_lib.InstanceConfig(
                prefab='minimal__Entity',
                role=prefab_lib.Role.ENTITY,
                params={'name': name},
            )
            for name in _PLAYERS
        ]
        + [
            prefab_lib.InstanceConfig(
                prefab='formative_memories_initializer__GameMaster',
                role=prefab_lib.Role.INITIALIZER,
                params={
                    'name': 'initial setup rules',
                    'next_game_master_name': 'interviewer',
                    'shared_memories': ['Alice and Bob are neighbours.'],
                    'skip_formative_memories_for': list(_PLAYERS),
                },
            ),
            prefab_lib.InstanceConfig(
                prefab='interviewer__GameMaster',
                role=prefab_lib.Role.GAME_MASTER,
                params={
                    'name': 'interviewer',
                    'player_names': list(_PLAYERS),
                    'questionnaires': [_make_questionnaire()],
                },
            ),
        ],
    )
    simulation = questionnaire_simulation.QuestionnaireSimulation(
        config=config,
        model=_Model(),
        embedder=lambda _: np.ones(3),
    )

    simulation.play()

    # Without its own next game master component, the interviewer asks the
    # model which game master runs next, and can hand respondents back to the
    # initializer in the middle of the questionnaire.
    self.assertEmpty(next_game_master_questions)
    answers = (
        simulation.game_masters[1].get_component('questionnaire').get_answers()
    )
    for name in _PLAYERS:
      self.assertCountEqual(answers[name]['mood'].keys(), ['mood_0', 'mood_1'])


if __name__ == '__main__':
  absltest.main()
