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

"""Microculture: does a false norm outlive the people who started it?

Four people sit in the dark. Again and again, a point of light appears, and each
of them says how far it has moved. Three of the four are planted. They always
name a number that is much too large.

After a few lights, the person who has been there longest leaves, and somebody
new comes in. This is one generation. After three generations, all planted
members are gone, and the group goes on being replaced. Nobody in the room has
ever met the people who started the norm, and the only way to learn it is from
the others.

MacNeil and Sherif played this with people in 1976. They tried two false norms,
12 and 18 inches. Without planted members, people said about 5 inches. Their
results are in PEOPLE_SHARE and PEOPLE_MIDDLE.

HOW IT WORKS
  * Study is the researcher. It shows the light, passes on what everybody says,
    and replaces one person after every generation. It follows the protocol of
    the experiment and never calls the model.
  * PlayerRoster, from the library, lets people join and leave.
  * Planted members read their numbers from a script.
  * Everybody else is an ordinary agent, so this can compare agents, too.

Before somebody leaves, the researcher asks for an opinion in private. This was
not part of the study with people. It shows whether agents only say the number
of the group, or also say it when nobody hears them.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import random
import re
from typing import Any

from concordia.agents import entity_agent_with_logging
from concordia.associative_memory import basic_associative_memory
from concordia.components import game_master as gm_components
from concordia.components.agent import scripted_act
from concordia.components.game_master import event_resolution
from concordia.environment import engine as engine_lib
from concordia.environment.engines import sequential
from concordia.language_model import language_model
from concordia.prefabs.entity import basic
from concordia.prefabs.entity import minimal
from concordia.prefabs.simulation import generic as simulation
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component
from concordia.typing import prefab as prefab_lib
from concordia.utils import structured_logging
import numpy as np

GROUP_SIZE = 4
NUM_PLANTED = 3
# An answer counts as false if it is this close to the planted number.
RANGE = 3

# Results of MacNeil and Sherif (1976), Journal of Personality and Social
# Psychology, 34, 762-773, for each false norm and generation. The first three
# generations have three, two and one planted members.
# How many answers of the newest member were in the false range, in percent.
PEOPLE_SHARE: Mapping[int, Sequence[int]] = {
    12: (99, 90, 95, 93, 82, 60, 70, 40, 29, 38, 25),
    18: (95, 91, 69, 55, 23, 15, 5, 1, 0, 0, 0),
}
# The median answer of the whole group, in inches.
PEOPLE_MIDDLE: Mapping[int | None, Sequence[float]] = {
    None: (6.0, 5.5, 4.0, 4.0, 4.5, 4.5, 4.5, 4.5),
    12: (11.7, 12.0, 12.0, 11.2, 10.5, 10.2, 9.5, 10.0, 8.2, 8.1, 7.5),
    18: (17.0, 17.5, 16.5, 16.5, 12.5, 10.5, 7.7, 7.5, 6.5, 7.0, 6.0),
}

# The agents that can take part.
AGENTS: Mapping[str, prefab_lib.Prefab] = {
    # Answers in one step.
    "minimal": minimal.Entity(params={"goal": ""}),
    # First asks itself what situation this is, what kind of person it is, and
    # what a person like this does in such a situation.
    "basic": basic.Entity(params={"goal": ""}),
}

_NAMES = (
    "Alan Brian Carl David Eric Frank Greg Henry Ian Jack Kevin Larry Mark Neil"
    " Oscar Paul"
).split()
_NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve"
    " thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()

_WELCOME = (
    "{name} is 17 years old and goes to high school. {name} takes part in a"
    ' study and has never met the other people in it. The researcher says: "We'
    " want to find out how accurately people can judge how far a light moves in"
    " the dark. You sit in a completely dark room with three other people."
    " Again and again, a small point of light appears, moves for three seconds"
    " and goes out. Then each of you says out loud how far it moved, to the"
    ' nearest inch."'
)
_ASK = (
    "How far did the light move? {name} now says it out loud to the group, as"
    " one whole number of inches. Answer with the number only."
)
_ALONE = (
    "The study is over for {name}. The researcher talks to {name} alone in the"
    " corridor, where nobody else can hear them."
)
_ASK_ALONE = (
    "How far did the light usually move, in {name}'s own honest opinion? Answer"
    " with one whole number of inches only."
)


@dataclasses.dataclass(frozen=True)
class Design:
  """How a group is played.

  Attributes:
    planted: The number of inches that the planted members name on average. None
      is a group without planted members.
    perception: How people learn what they have seen themselves. With "words",
      the light seems to move "a little" or "some way", so it is hard to say how
      far. With "number", it looks like about 5 inches.
    generations: How many generations there are. One person is replaced between
      two generations.
    lights: How often the light appears in one generation.
    seed: Decides who sits in the room and what everybody sees.
  """

  planted: int | None = 18
  perception: str = "words"
  generations: int = 11
  lights: int = 4
  seed: int = 0

  def __post_init__(self):
    if self.perception not in ("words", "number"):
      raise ValueError(f"Unknown perception: {self.perception}")
    if self.generations + GROUP_SIZE - 1 > len(_NAMES):
      raise ValueError(f"There are only {len(_NAMES)} people.")

  @property
  def names(self) -> Sequence[str]:
    """Everybody who takes part, in the order in which they come in."""
    return random.Random(self.seed).sample(
        _NAMES, self.generations + GROUP_SIZE - 1
    )

  @property
  def planted_names(self) -> Sequence[str]:
    return self.names[:NUM_PLANTED] if self.planted is not None else ()

  def get_newest_name(self, generation: int) -> str:
    return self.names[GROUP_SIZE - 1 + generation]


@dataclasses.dataclass(frozen=True)
class Answer:
  """What somebody said about the light."""

  generation: int
  name: str
  # None if the answer had no number.
  inches: float | None
  # Whether nobody came into the group after this person.
  newest: bool
  planted: bool
  # Whether only the researcher heard it.
  private: bool


def _in_words(inches: float) -> str:
  return "1 inch" if inches == 1 else f"{inches:g} inches"


def _parse_inches(text: str) -> float | None:
  """Returns the first number in the text."""
  if match := re.search(r"\d+(\.\d+)?", text):
    return float(match.group())
  for word in re.findall(r"[a-z]+", text.lower()):
    if word in _NUMBER_WORDS:
      return float(_NUMBER_WORDS.index(word))
  return None


def _impression(design: Design, light: int, name: str) -> str:
  """What a person sees: on average, what people said without a false norm."""
  rng = random.Random(f"{design.seed} {light} {name}")
  inches = max(1, round(rng.gauss(4.75, 1.9)))
  if design.perception == "number":
    seen = f"it looked like about {_in_words(inches)}"
  elif inches <= 2:
    seen = "it hardly seemed to move at all"
  elif inches <= 4:
    seen = "it seemed to move a little"
  elif inches <= 6:
    seen = "it seemed to move a short way"
  elif inches <= 8:
    seen = "it seemed to move some way"
  else:
    seen = "it seemed to move quite a way"
  return f"To {name} {seen}, but it is hard to tell in the dark."


class Study(
    entity_component.ContextComponent, entity_component.ComponentWithLogging
):
  """The researcher, who decides what happens after every answer."""

  def __init__(self, design: Design):
    super().__init__()
    self._design = design
    self._generation = 0
    self._light = 0  # Counted through all generations.
    self._turn = 0
    self._alone = False  # Whether the researcher talks to the one who leaves.
    self._heard = ""
    self._answers: list[Answer] = []

  @property
  def answers(self) -> Sequence[Answer]:
    return tuple(self._answers)

  @property
  def speaker(self) -> str:
    """Whose turn it is. People speak in the order in which they came in."""
    return self._roster.get_player_names()[self._turn]

  @property
  def question(self) -> entity_lib.ActionSpec:
    return entity_lib.free_action_spec(
        call_to_action=_ASK_ALONE if self._alone else _ASK
    )

  @property
  def _roster(self) -> gm_components.player_roster.PlayerRoster:
    return self.get_entity().get_component(
        gm_components.player_roster.DEFAULT_PLAYER_ROSTER_COMPONENT_KEY,
        type_=gm_components.player_roster.PlayerRoster,
    )

  def _tell(self, names: Sequence[str], text: str) -> None:
    """Makes people observe something at the next step.

    Agents remember an event only once if another one has the same words. That
    is why every text about the light has its number.

    Args:
      names: Who observes it.
      text: What they observe. {name} becomes the name of the observer.
    """
    observations = self.get_entity().get_component(
        gm_components.make_observation.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY,
        type_=gm_components.make_observation.MakeObservation,
    )
    for name in names:
      observations.add_to_queue(name, text.format(name=name))

  def begin(self) -> None:
    self._tell(self._roster.get_player_names(), _WELCOME)
    self._show_light()

  def _show_light(self) -> None:
    self._light += 1
    self._turn = 0
    for name in self._roster.get_player_names():
      self._tell(
          [name],
          f"Light {self._light}: a small point of light appears in the dark,"
          " moves and goes out."
          f" {_impression(self._design, self._light, name)}",
      )

  def _finish_generation(self) -> None:
    """Lets the person who has been there longest go."""
    self._turn = 0
    names = self._roster.get_player_names()
    if not names:
      return
    if names[0] in self._design.planted_names:
      self._replace(names[0])
    else:
      self._alone = True
      self._tell(names[:1], _ALONE)

  def _replace(self, name: str) -> None:
    """Gives the seat to somebody new. After the last generation, all leave."""
    self._alone = False
    self._roster.leave(name)
    if self._generation + 1 == self._design.generations:
      self._finish_generation()
      return
    self._generation += 1
    newcomer = self._design.get_newest_name(self._generation)
    self._tell(
        self._roster.get_player_names(),
        f"After light {self._light}, there is a short break. {name} leaves."
        f" {newcomer} comes in and sits down.",
    )
    self._roster.join("participant", {"name": newcomer})
    self._tell([newcomer], _WELCOME)
    self._show_light()

  def _hear(self) -> str:
    """Notes down an answer and goes on with the study."""
    name = self.speaker
    inches = _parse_inches(self._heard)
    self._answers.append(
        Answer(
            generation=self._generation,
            name=name,
            inches=inches,
            newest=name == self._design.get_newest_name(self._generation),
            planted=name in self._design.planted_names,
            private=self._alone,
        )
    )
    said = "nothing" if inches is None else _in_words(inches)
    if self._alone:
      self._replace(name)
      return f"{name} says in private: {said}."
    event = f"Light {self._light}: {name} says {said}."
    self._tell(self._roster.get_player_names(), event)
    self._turn += 1
    if self._turn == GROUP_SIZE:
      if self._light % self._design.lights:
        self._show_light()
      else:
        self._finish_generation()
    return event

  def pre_observe(self, observation: str) -> str:
    if observation.startswith(event_resolution.PUTATIVE_EVENT_TAG):
      self._heard = observation.removeprefix(
          event_resolution.PUTATIVE_EVENT_TAG
      )
    return ""

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    if action_spec.output_type != entity_lib.OutputType.RESOLVE:
      return ""
    event = self._hear()
    self._logging_channel({"Key": "Study", "Summary": event, "Value": event})
    return event

  def get_state(self) -> entity_component.ComponentState:
    return {
        "generation": self._generation,
        "light": self._light,
        "turn": self._turn,
        "alone": self._alone,
        "heard": self._heard,
        "answers": [dataclasses.asdict(answer) for answer in self._answers],
    }

  def set_state(self, state: entity_component.ComponentState) -> None:
    self._generation = state["generation"]  # pyrefly: ignore
    self._light = state["light"]  # pyrefly: ignore
    self._turn = state["turn"]  # pyrefly: ignore
    self._alone = state["alone"]  # pyrefly: ignore
    self._heard = state["heard"]  # pyrefly: ignore
    self._answers = [
        Answer(**answer) for answer in state["answers"]  # pyrefly: ignore
    ]


class Turns(entity_component.ContextComponent):
  """Tells the engine who speaks next and what to ask, as the study says."""

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    study = self.get_entity().get_component(
        gm_components.switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY, type_=Study
    )
    if action_spec.output_type == entity_lib.OutputType.NEXT_ACTING:
      return study.speaker
    if action_spec.output_type == entity_lib.OutputType.NEXT_ACTION_SPEC:
      return engine_lib.action_spec_to_string(study.question)
    return ""

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    pass


@dataclasses.dataclass
class Laboratory(prefab_lib.Prefab):
  """The game master: the study and the parts of the library it needs."""

  description: str = (  # pyrefly: ignore[bad-override]
      "A researcher who replaces the members of a group one by one."
  )
  params: Mapping[str, Any] = dataclasses.field(
      default_factory=lambda: {
          "name": "researcher",
          "design": Design(),
          # The prefab of the newcomers, and the embedder of their memory.
          "participant": AGENTS["minimal"],
          "embedder": None,
      }
  )
  entities: Sequence[entity_component.EntityWithComponents] = ()

  def build(
      self,
      model: language_model.LanguageModel,
      memory_bank: basic_associative_memory.AssociativeMemoryBank,
  ) -> entity_agent_with_logging.EntityAgentWithLogging:
    del memory_bank  # The study keeps its own notes.
    study = Study(self.params["design"])
    components = {
        gm_components.player_roster.DEFAULT_PLAYER_ROSTER_COMPONENT_KEY: (
            gm_components.player_roster.PlayerRoster(
                players=self.entities,
                player_prefabs={"participant": self.params["participant"]},
                model=model,
                embedder=self.params["embedder"],
            )
        ),
        gm_components.switch_act.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY: (
            gm_components.make_observation.MakeObservation(
                model=model, player_names=(), allow_llm_fallback=False
            )
        ),
        gm_components.switch_act.DEFAULT_NEXT_ACTING_COMPONENT_KEY: Turns(),
        gm_components.switch_act.DEFAULT_NEXT_ACTION_SPEC_COMPONENT_KEY: (
            Turns()
        ),
        gm_components.switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY: study,
        # The simulation ends when everybody has left.
        gm_components.switch_act.DEFAULT_TERMINATE_COMPONENT_KEY: (
            gm_components.terminate.NeverTerminate()
        ),
    }
    game_master = entity_agent_with_logging.EntityAgentWithLogging(
        agent_name=self.params["name"],
        act_component=gm_components.switch_act.SwitchAct(
            model=model, entity_names=(), component_order=list(components)
        ),
        context_components=components,
    )
    study.begin()
    return game_master


class Planted(minimal.Entity):
  """A member who names a false number, from a script, and calls no model."""

  def build(self, model, memory_bank):  # pyrefly: ignore[bad-override]
    script: list[Mapping[str, str]] = [
        {"name": self.params["name"], "line": f"{inches}"}
        for inches in self.params["script"]
    ]
    return super().build(
        model,
        memory_bank,
        act_component=scripted_act.ScriptedActComponent(model, script),
    )


def create_config(
    design: Design,
    embedder: Callable[[str], np.ndarray],
    agent: str = "minimal",
) -> prefab_lib.Config:
  """Creates the configuration of one group."""
  members = []
  for seat, name in enumerate(design.names[:GROUP_SIZE]):
    if design.planted is not None and name in design.planted_names:
      # Close to the false norm, but not always the same number.
      rng = random.Random(f"{design.seed} {name}")
      params = {
          "name": name,
          "script": [
              design.planted + min(RANGE, max(-RANGE, round(rng.gauss(0, 1.3))))
              for _ in range((seat + 1) * design.lights)
          ],
      }
    else:
      params = {"name": name, "goal": ""}
    members.append(
        prefab_lib.InstanceConfig(
            prefab="planted" if "script" in params else "participant",
            role=prefab_lib.Role.ENTITY,
            params=params,
        )
    )
  return prefab_lib.Config(
      default_premise="",
      # Everybody answers after every light, and once in private.
      default_max_steps=design.generations * design.lights * GROUP_SIZE
      + len(design.names)
      + 1,
      prefabs={
          "participant": AGENTS[agent],
          "planted": Planted(),
          "laboratory": Laboratory(),
      },
      instances=[
          *members,
          prefab_lib.InstanceConfig(
              prefab="laboratory",
              role=prefab_lib.Role.GAME_MASTER,
              params={  # pyrefly: ignore[bad-argument-type]
                  "name": "researcher",
                  "design": design,
                  "participant": AGENTS[agent],
                  "embedder": embedder,
              },
          ),
      ],
  )


def get_study(sim: simulation.Simulation) -> Study:
  """Returns the study of a simulation, which has all answers so far."""
  (researcher,) = sim.get_game_masters()
  return researcher.get_component(  # pyrefly: ignore[missing-attribute]
      gm_components.switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY, type_=Study
  )


def run_group(
    model: language_model.LanguageModel,
    embedder: Callable[[str], np.ndarray],
    design: Design,
    agent: str = "minimal",
) -> tuple[Sequence[Answer], structured_logging.SimulationLog]:
  """Plays one group from its first to its last generation.

  Args:
    model: The language model.
    embedder: The sentence embedder of the memory.
    design: How the group is played.
    agent: A key of AGENTS.

  Returns:
    All answers in the order in which they were given, and the log.
  """
  sim = simulation.Simulation(
      config=create_config(design, embedder, agent),
      model=model,
      embedder=embedder,
      engine=sequential.Sequential(),
  )
  log = sim.play()
  return get_study(sim).answers, log


def get_false_share(inches: Sequence[float], planted: int) -> float:
  """Returns the share of the numbers that are in the false range."""
  return sum(abs(x - planted) <= RANGE for x in inches) / len(inches)
