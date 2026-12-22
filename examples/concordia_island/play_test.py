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

"""Tests for Island Play Mode using real residents and conversation state."""

from concurrent import futures
import time

from absl.testing import absltest
from concordia.associative_memory import basic_associative_memory
from concordia.components.agent import action_spec_ignored
from concordia.environment import engine
from concordia.language_model import no_language_model
from concordia.typing import entity
from examples.concordia_island import human_player
from examples.concordia_island import play
from examples.concordia_island.prefabs import esa_island_entity
from examples.concordia_island.sim import conversation


class PlayTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cast = play.residents('Debra White', 3)

  def setUp(self):
    super().setUp()
    self.human, self.other, self.remote = self.cast
    work_place = self.human.work_place
    self.assertIsNotNone(work_place)
    self.assertEqual(self.other.work_place, work_place)
    self.work_place = work_place
    self.session = human_player.Session(
        self.human.name,
        self.human.original_backstory,
        self.human.formative_memories,
    )
    self.pool = futures.ThreadPoolExecutor()
    self.addCleanup(self.pool.shutdown)
    self.addCleanup(self.session.close)

  def _turn(self):
    deadline = time.monotonic() + 5
    while not (turn := self.session.snapshot()['turn']):
      self.assertLess(time.monotonic(), deadline)
      time.sleep(0.01)
    return turn

  def test_esa_sections_come_from_resident_components(self):
    # Check the actual prefab and its component labels without invoking a
    # provider or inventing the resident's thoughts.
    prefab = esa_island_entity.ESAIslandEntity(
        params={
            'name': self.human.name,
            'home_place': self.human.home_place,
            'work_place': self.work_place,
            'personality': self.human.personality,
            'backstory': self.human.original_backstory,
            'formative_memories': self.human.formative_memories,
            'player_session': self.session,
        }
    )
    agent = prefab.build(
        model=no_language_model.NoLanguageModel(),
        memory_bank=basic_associative_memory.AssociativeMemoryBank(
            sentence_embedder=play._embed
        ),
    )
    acting = agent.get_act_component()
    self.assertIsInstance(acting, human_player.PlayerAct)
    components = agent.get_all_context_components()
    cognitive = (
        'WorkingMemory',
        'EmotionalExperience',
        'EmotionalExpression',
        'SituationPerception',
        'SelfPerception',
        'MovementDecision',
        'PersonBySituation',
    )
    labels = {}
    for name in (*cognitive, 'ExperienceReflection'):
      component = components[name]
      self.assertIsInstance(component, action_spec_ignored.ActionSpecIgnored)
      labels[name] = component.get_pre_act_label()
    pending = self.pool.submit(
        acting.get_action_attempt, labels, entity.DEFAULT_ACTION_SPEC
    )
    turn = self._turn()
    sections = self.session.snapshot()['sections']
    for name in cognitive:
      self.assertEqual(sections[name], labels[name].strip())
    reflection = components['ExperienceReflection'].get_state()
    self.assertIn(
        str(reflection['tick_count']), sections['ExperienceReflection']
    )
    self.assertIn(str(reflection['results']), sections['ExperienceReflection'])
    action = f'Walk to {self.work_place}.'
    self.session.submit(turn['turn_id'], action)
    self.assertEqual(pending.result(timeout=5), action)

  def test_cast(self):
    self.assertEqual(self.human.name, 'Debra White')
    self.assertLen({p.name for p in self.cast}, len(self.cast))
    with self.assertRaisesRegex(ValueError, 'Unknown resident'):
      play.residents('', len(self.cast))
    with self.assertRaisesRegex(ValueError, 'agents'):
      play.residents(self.human.name, 1)

  def test_only_colocated_names_visible(self):
    self.session.set_scene(
        '',
        {
            self.human.name: self.work_place,
            self.other.name: self.work_place,
            self.remote.name: self.remote.home_place,
        },
    )
    state = self.session.snapshot()
    self.assertEqual(state['nearby'], [self.other.name])
    self.assertNotIn(self.remote.name, str(state))
    state['nearby'].clear()
    self.assertEqual(self.session.snapshot()['nearby'], [self.other.name])

  def test_history_replaces_same_tick_and_does_not_track_others(self):
    self.session.set_scene('', {self.human.name: self.human.home_place})
    self.session.set_scene(
        '',
        {
            self.human.name: self.work_place,
            self.other.name: self.work_place,
            self.remote.name: self.remote.home_place,
        },
    )
    self.session.set_scene(
        '',
        {
            self.human.name: self.human.home_place,
            self.other.name: self.work_place,
        },
        tick=1,
    )
    history = self.session.history()
    self.assertEqual(history['evidence_ticks'], [0, 1])
    self.assertNotIn(self.remote.name, str(history))
    self.assertIn(self.other.name, history['ticks'][0]['agents'])
    self.assertNotIn(self.other.name, history['ticks'][1]['agents'])
    self.assertNotIn(self.other.home_place, str(history))
    history['ticks'][0]['agents'].clear()
    self.assertNotEmpty(self.session.history()['ticks'][0]['agents'])
    self.assertEqual(
        self.session.snapshot()['player']['memories'],
        self.human.formative_memories,
    )

  def test_auto_sim_releases_turn_and_propagates_cancellation(self):
    # Cancel a decision before execution: no inference or invented response.
    contexts = {'LocationInfo': self.human.home_place}
    delegated = futures.Future()
    delegated.cancel()
    self.assertFalse(self.session.snapshot()['can_delegate'])
    pending = self.pool.submit(
        self.session.act, contexts=contexts, decide=delegated.result
    )
    turn = self._turn()
    self.assertTrue(self.session.snapshot()['can_delegate'])
    self.assertEqual(self.session.snapshot()['sections'], contexts)
    self.session.set_auto_sim(True)
    with self.assertRaises(futures.CancelledError):
      pending.result(timeout=5)
    self.assertIsNone(self.session.snapshot()['turn'])
    with self.assertRaises(ValueError):
      self.session.submit(turn['turn_id'], self.human.home_place)
    self.session.set_auto_sim(False)
    self.assertFalse(self.session.snapshot()['auto_sim'])

  def test_action_then_speech(self):
    pending = self.pool.submit(self.session.act)
    action = self._turn()
    self.assertEqual(action['kind'], 'action')
    self.assertIn(self.human.name, action['prompt'])
    plan = f'1. Walk to {self.work_place}.'
    self.session.submit(action['turn_id'], plan)
    self.assertEqual(pending.result(timeout=5), plan)

    spec = engine.action_spec_parser(
        engine.action_spec_to_string(entity.DEFAULT_SPEECH_ACTION_SPEC)
    )
    pending = self.pool.submit(self.session.act, spec)
    speech = self._turn()
    self.assertEqual(speech['kind'], 'dialogue')
    with self.assertRaises(ValueError):
      self.session.submit(action['turn_id'], plan)
    line = f'I work at {self.work_place}.'
    self.session.submit(speech['turn_id'], line)
    self.assertEqual(pending.result(timeout=5), line)
    self.assertIn(line, self.session.snapshot()['observations'][-1])

  def test_live_dialogue_includes_last_line_but_not_other_conversations(self):
    state = conversation.AsyncConversationState([p.name for p in self.cast])
    state.observe_live(self.human.name, self.session.observe)
    state.create_conversation(
        (self.remote.name, self.other.name), self.work_place, max_turns=1
    )
    self.assertTrue(
        state.add_utterance(self.remote.name, self.remote.original_backstory)
    )
    self.assertEmpty(self.session.snapshot()['observations'])
    state.create_conversation(
        (self.human.name, self.other.name), self.work_place, max_turns=2
    )
    self.assertIn(self.other.name, state.get_dialogue_context(self.human.name))
    self.assertTrue(
        state.add_utterance(self.human.name, self.human.original_backstory)
    )
    self.assertEmpty(state.get_dialogue_context(self.human.name))
    self.assertTrue(
        state.add_utterance(self.other.name, self.other.original_backstory)
    )
    self.assertFalse(state.is_in_conversation(self.human.name))
    self.assertEqual(
        self.session.snapshot()['observations'],
        [f'{self.other.name}: "{self.other.original_backstory}"'],
    )

  def test_error_cancels_wait_without_exposing_private_details(self):
    pending = self.pool.submit(self.session.act)
    self._turn()
    self.session.close(TimeoutError(self.remote.original_backstory))
    with self.assertRaises(RuntimeError):
      pending.result(timeout=5)
    state = self.session.snapshot()
    self.assertEqual(state['status'], 'error')
    self.assertIsNone(state['turn'])
    self.assertIn('TimeoutError', state['error'])
    self.assertNotIn(self.remote.original_backstory, state['error'])


if __name__ == '__main__':
  absltest.main()
