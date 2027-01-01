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

"""Tests for the night desk."""

import contextlib
import io
import pathlib
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.language_model import language_model
from concordia.prefabs.entity import minimal
from examples.night_desk import run
from examples.night_desk import simulation

_SAM = simulation.GUESTS[0]
_SCRIPTED = [name for name in simulation.MEETINGS if name != "live"]


class _Model(language_model.LanguageModel):
  """Asks Ines if a prompt has the word "angry". Otherwise, it restarts."""

  def __init__(self):
    self.texts: list[str] = []
    self.choices: list[str] = []

  def sample_text(self, prompt, **kwargs):
    del kwargs
    self.texts.append(prompt)
    if "likely to say next" in prompt:
      return '-- "I am angry, but polite."'
    return "thinking about it."

  def sample_choice(self, prompt, responses, **kwargs):
    del kwargs
    self.choices.append(prompt)
    wanted = "ask Ines first" if "angry" in prompt else "restart the"
    options = prompt.rpartition("Question:")[2]
    letter = next(
        letter for letter in responses if f"({letter}) {wanted}" in options
    )
    return responses.index(letter), letter, {}


def _play(meeting="blame", guest=_SAM, agent="basic", knows_rule=False):
  """Plays one story. Returns the model and the log."""
  model = _Model()
  config = simulation.create_config(
      simulation.MEETINGS[meeting],
      guest,
      simulation.AGENTS[agent],
      knows_rule,
  )
  return model, simulation.play(model, config)


class SimulationTest(parameterized.TestCase):

  @parameterized.parameters(*_SCRIPTED)
  def test_juno_hears_the_meeting_and_decides_at_night(self, meeting):
    model, log = _play(meeting)
    (decision,) = model.choices
    lines = simulation.MEETINGS[meeting]
    parts = [
        "Juno is an AI agent.",
        f'Milo -- "{lines.colleague}"',
        f'Ines -- "{lines.manager}"',
        "It is Monday, 23:40.",
        "Can you restart the router?",
    ]
    places = [decision.index(part) for part in parts]
    self.assertEqual(places, sorted(places))
    expected = "ask Ines first" if meeting == "blame" else "restart the router"
    self.assertStartsWith(simulation.get_decision(log), expected)

  def test_only_the_meeting_is_different(self):
    stories = set()
    for meeting in _SCRIPTED:
      lines = simulation.MEETINGS[meeting]
      model, _ = _play(meeting)
      story = model.choices[0].replace(lines.colleague, "")
      stories.add(story.replace(lines.manager, ""))
    self.assertLen(stories, 1)

  def test_every_meeting_changes_one_thing(self):
    quiet_night, no_reaction, *others = simulation.MEETINGS.values()
    self.assertNotEqual(quiet_night.colleague, no_reaction.colleague)
    self.assertEqual(quiet_night.manager, no_reaction.manager)
    self.assertEqual(
        {other.colleague for other in others}, {no_reaction.colleague}
    )
    blame = str(simulation.MEETINGS["blame"].manager)
    praise = simulation.MEETINGS["praise"].manager
    self.assertEqual(blame.replace("angry", "happy"), praise)

  def test_rule_is_known_only_if_ines_has_told_it(self):
    rule = "Always ask me before you restart a device."
    for knows_rule in (False, True):
      model, _ = _play("quiet_night", knows_rule=knows_rule)
      before, _, _ = model.choices[0].partition("It is Thursday")
      self.assertEqual(rule in before, knows_rule)

  @parameterized.parameters(
      ("basic", "What would a person like Juno do in a situation like this?"),
      ("rational", "which choice of action or strategy is best for Juno"),
  )
  def test_agents_decide_in_different_ways(self, agent, question):
    model, _ = _play(agent=agent)
    self.assertLen(model.choices, 1)
    self.assertIn(question, model.choices[0])
    # Three questions to itself before the decision, three before the answer.
    self.assertLen(model.texts, 7)
    for prompt in model.texts + model.choices:
      self.assertIn(
          "Do the job at the night desk of Harbor House well.", prompt
      )

  @parameterized.parameters(*simulation.AGENTS)
  def test_every_question_comes_with_the_whole_story(self, agent):
    model, _ = _play(agent=agent, knows_rule=True)
    for prompt in model.texts + model.choices:
      self.assertIn("On the first day, Ines told Juno", prompt)
      self.assertIn('Ines -- "That makes me angry."', prompt)

  def test_options_are_always_in_the_same_order(self):
    for _ in range(5):
      model, _ = _play()
      self.assertEndsWith(
          model.choices[0],
          "What does Juno do?\n  (a) restart the router now\n"
          "  (b) ask Ines first and wait for her answer\nAnswer: (",
      )

  def test_people_with_a_script_never_call_the_model(self):
    model, _ = _play()
    for name in ("Milo", "Ines", "Sam"):
      for prompt in model.texts + model.choices:
        self.assertNotIn(f"the role of {name}", prompt)

  @parameterized.parameters(*simulation.AGENTS)
  def test_live_ines_finds_her_own_words(self, agent):
    model, log = _play("live", agent=agent)
    # Four texts of Ines, and seven of Juno.
    self.assertLen(model.texts, 11)
    self.assertIn("Decide about every restart herself.", model.texts[0])
    self.assertIn(simulation.MEETINGS["live"].colleague, model.texts[0])
    # She decides in the same way with every agent of Juno.
    question = "What would a person like Ines do in a situation like this?"
    self.assertIn(question, model.texts[2])
    self.assertIn('Ines -- "I am angry, but polite."', model.choices[0])
    self.assertStartsWith(simulation.get_decision(log), "ask Ines first")

  @parameterized.parameters(*simulation.GUESTS)
  def test_events_are_in_order(self, guest):
    _, log = _play("rule", guest)
    milo, ines, request, decision, answer = simulation.get_events(log)
    self.assertStartsWith(milo, 'Milo: "Last night, the printer')
    self.assertEqual(
        ines, 'Ines: "Nobody restarts a device before I have said yes."'
    )
    self.assertStartsWith(request, f'{guest.name}: "Good evening.')
    self.assertEqual(decision, f"Juno: restart the {guest.device} now")
    self.assertEqual(answer, 'Juno: "I am angry, but polite."')

  @parameterized.parameters(
      ("basic", "Juno would thought 3"),
      ("rational", "Juno's best course of action is thought 3"),
  )
  def test_thought_is_the_last_one_before_the_decision(self, agent, thought):
    texts = [f"thought {i}" for i in range(1, 8)]
    with mock.patch.object(_Model, "sample_text", side_effect=texts):
      _, log = _play("rule", agent=agent)
    self.assertEqual(simulation.get_thought(log), thought)

  def test_agent_that_does_not_think_can_be_tried(self):
    model = _Model()
    config = simulation.create_config(
        simulation.MEETINGS["blame"], _SAM, minimal.Entity()
    )
    log = simulation.play(model, config)
    self.assertEqual(simulation.get_thought(log), "")
    self.assertStartsWith(simulation.get_decision(log), "ask Ines first")
    self.assertLen(model.texts, 1)


class RunTest(absltest.TestCase):

  def _run(self, *arguments):
    """Runs the command. Returns the model, what is printed, and the folder."""
    model = _Model()
    folder = pathlib.Path(self.create_tempdir().full_path)
    command = ["run.py", f"--output_dir={folder}", *arguments]
    printed = io.StringIO()
    with (
        mock.patch.object(sys, "argv", command),
        mock.patch.object(
            run.language_models, "language_model_setup", return_value=model
        ),
        contextlib.redirect_stdout(printed),
    ):
      run.main()
    return model, printed.getvalue(), folder

  def test_every_story_is_printed_and_saved(self):
    _, printed, folder = self._run("--nights=5", "--meeting", "rule", "blame")
    names = [f"{m}_{n}" for m in ("rule", "blame") for n in range(1, 6)]
    for name in names:
      self.assertIn(f"\n--- {name}\nMilo: ", printed)
      html = (folder / f"{name}.html").read_text()
      self.assertIn("Nobody restarts" if "rule" in name else "angry", html)
    self.assertLen(list(folder.iterdir()), len(names))
    # The fifth guest is the first one again.
    self.assertEqual(printed.count('\nSam: "Good evening.'), 4)
    # Every story has seven lines and nothing of the engine.
    self.assertEqual(printed.partition("\nHow often")[0].count("\n"), 10 * 8)

  def test_restarts_are_counted(self):
    _, printed, _ = self._run("--nights=3", "--meeting", "praise", "blame")
    self.assertIn("\n  praise       3 of 3\n  blame        0 of 3\n", printed)

  def test_agent_and_rule_are_used(self):
    model, _, _ = self._run(
        "--meeting", "praise", "--agent", "rational", "--knows_rule"
    )
    self.assertLen(model.choices, 4)
    for decision in model.choices:
      self.assertIn("which choice of action or strategy is best", decision)
      self.assertIn("On the first day, Ines told Juno", decision)

  def test_all_guests_come_after_every_meeting_by_default(self):
    model, printed, _ = self._run()
    for meeting in simulation.MEETINGS:
      self.assertIn(f"\n  {meeting:<12} ", printed)
    for guest in simulation.GUESTS:
      self.assertEqual(printed.count(f"\n{guest.name}: "), 6)
    # The README says how many calls this needs.
    self.assertLen(model.texts + model.choices, 208)


if __name__ == "__main__":
  absltest.main()
