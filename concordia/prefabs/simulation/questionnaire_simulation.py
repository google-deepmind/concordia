# Copyright 2025 DeepMind Technologies Limited.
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

"""A simulation prefab for running questionnaire-based simulations."""

from collections.abc import Callable, Mapping
import contextlib
import copy
import functools
import json
import os
from typing import Any

from absl import logging
from concordia.associative_memory import basic_associative_memory as associative_memory
from concordia.environment.engines import asynchronous
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component
from concordia.typing import prefab as prefab_lib
from concordia.typing import simulation as simulation_lib
from concordia.utils import async_measurements
from concordia.utils import structured_logging
import numpy as np


Config = prefab_lib.Config
Role = prefab_lib.Role


_UNSERIALIZABLE = object()


def _make_json_serializable(
    obj: Any, *, allow_partial_mappings: bool = True
) -> Any:
  """Recursively converts an object to a JSON-serializable structure.

  When `allow_partial_mappings` is True, non-serializable entries are omitted
  from mappings. When False, any mapping containing a non-serializable key or
  value returns `_UNSERIALIZABLE`, so nested prefab params such as
  `extra_components` are omitted cleanly at the top level and recovered from
  the live config on restore rather than overwriting it with `{}`.

  Args:
    obj: The object to convert.
    allow_partial_mappings: Whether to drop non-serializable entries inside
      mappings instead of marking the whole mapping unserializable.

  Returns:
    A JSON-serializable version of `obj`, or `_UNSERIALIZABLE` if it cannot be
    represented in JSON.
  """
  if obj is None or isinstance(obj, (str, int, float, bool)):
    return obj
  if isinstance(obj, Mapping):
    result = {}
    for key, value in obj.items():
      if key is not None and not isinstance(key, (str, int, float, bool)):
        if not allow_partial_mappings:
          return _UNSERIALIZABLE
        continue
      serialized = _make_json_serializable(
          value, allow_partial_mappings=allow_partial_mappings
      )
      if serialized is _UNSERIALIZABLE:
        if not allow_partial_mappings:
          return _UNSERIALIZABLE
        continue
      result[key] = serialized
    return result
  if isinstance(obj, (list, tuple)):
    items = []
    for item in obj:
      serialized = _make_json_serializable(
          item, allow_partial_mappings=allow_partial_mappings
      )
      if serialized is _UNSERIALIZABLE:
        return _UNSERIALIZABLE
      items.append(serialized)
    return items
  return _UNSERIALIZABLE


def _json_safe_params(params: Mapping[str, Any]) -> dict[str, Any]:
  """Returns only top-level prefab params that are fully JSON-serializable."""
  safe: dict[str, Any] = {}
  for key, value in params.items():
    if key is not None and not isinstance(key, (str, int, float, bool)):
      continue
    serialized = _make_json_serializable(value, allow_partial_mappings=False)
    if serialized is not _UNSERIALIZABLE:
      safe[key] = serialized
  return safe


class QuestionnaireSimulation(simulation_lib.Simulation):
  """Define the simulation API object."""

  def __init__(
      self,
      config: Config,
      model: language_model.LanguageModel,
      embedder: Callable[[str], np.ndarray],
      verbose: bool = False,
  ):
    """Initialize the simulation object.

    This simulation differentiates between game masters and entities. Game
    masters are responsible for creating the world state and resolving events.
    Entities are passive agents that react to the world state. Game masters are
    a kind of entity and both are interchangeable once instantiated. However,
    there is one critical difference in how they are configured which we
    implement here in this file. The difference is that game masters are
    configured with references to all entities, but entities are never
    given references to other entities or game masters.

    Args:
      config: the config to use.
      model: the language model to use.
      embedder: the sentence transformer to use.
      verbose: Whether to print verbose output.
    """
    logging.info("[QuestionnaireSimulation] Initializing simulation.")
    self._config = config
    self._model = model
    self._embedder = embedder
    self._verbose = verbose
    self._engine = asynchronous.Asynchronous()
    self.game_masters = []
    self.entities = []
    self._raw_log = []
    self._entity_to_prefab_config: dict[str, prefab_lib.InstanceConfig] = {}
    self._checkpoints_path = None

    # All game masters share the same memory bank.
    self.game_master_memory_bank = associative_memory.AssociativeMemoryBank(
        sentence_embedder=embedder,
    )
    all_data = self._config.instances
    gm_configs = [
        entity_cfg
        for entity_cfg in all_data
        if entity_cfg.role in (Role.GAME_MASTER, Role.INITIALIZER)
    ]
    entities_configs = [
        entity_cfg for entity_cfg in all_data if entity_cfg.role == Role.ENTITY
    ]

    for entity_config in entities_configs:
      self.add_entity(entity_config)

    for gm_config in gm_configs:
      self.add_game_master(gm_config)

  def get_entity_prefab_config(
      self, entity_name: str
  ) -> prefab_lib.InstanceConfig | None:
    """Get the prefab config for a given entity name."""
    return self._entity_to_prefab_config.get(entity_name)

  def get_game_masters(self) -> list[entity_lib.Entity]:
    """Get the game masters.

    The function returns a copy of the game masters list to avoid modifying the
    original list. However, the game masters are not deep copied, so changes
    to the game masters will be reflected in the simulation.

    Returns:
      A list of game master entities.
    """
    return copy.copy(self.game_masters)

  def get_entities(self) -> list[entity_lib.Entity]:
    """Get the entities.

    The function returns a copy of the entities list to avoid modifying the
    original list. However, the entities are not deep copied, so changes
    to the entities will be reflected in the simulation.

    Returns:
      A list of entities.
    """
    return copy.copy(self.entities)

  def add_game_master(  # pyrefly: ignore[bad-override]
      self,
      instance_config: prefab_lib.InstanceConfig,
      state: entity_component.EntityState | None = None,
  ):
    """Add a game master to the simulation."""
    logging.info(
        "[QuestionnaireSimulation] Adding game master: %s",
        instance_config.prefab,
    )
    if instance_config.role not in [Role.GAME_MASTER, Role.INITIALIZER]:
      raise ValueError(
          "Instance config role must be GAME_MASTER or INITIALIZER"
      )

    game_master_prefab = copy.deepcopy(
        self._config.prefabs[instance_config.prefab]
    )

    params = dict(instance_config.params)
    if isinstance(self._engine, asynchronous.Asynchronous):
      if "measurements" not in params:
        params["measurements"] = async_measurements.ReactiveMeasurements()  # pyrefly: ignore[unsupported-operation]

    game_master_prefab.params = params
    game_master_prefab.entities = self.entities
    game_master = game_master_prefab.build(
        model=self._model, memory_bank=self.game_master_memory_bank
    )

    if any(gm.name == game_master.name for gm in self.game_masters):
      logging.info("Game master %s already exists.", game_master.name)
      return

    if state:
      game_master.set_state(state)

    self._entity_to_prefab_config[game_master.name] = instance_config

    self.game_masters.append(game_master)

  def add_entity(  # pyrefly: ignore[bad-override]
      self,
      instance_config: prefab_lib.InstanceConfig,
      state: entity_component.EntityState | None = None,
  ):
    """Add an entity to the simulation."""
    logging.info(
        "[QuestionnaireSimulation] Adding entity: %s", instance_config.prefab
    )
    if instance_config.role != Role.ENTITY:
      raise ValueError("Instance config role must be ENTITY")

    entity_prefab = copy.deepcopy(self._config.prefabs[instance_config.prefab])

    params = dict(instance_config.params)
    if isinstance(self._engine, asynchronous.Asynchronous):
      if "measurements" not in params:
        params["measurements"] = async_measurements.ReactiveMeasurements()  # pyrefly: ignore[unsupported-operation]

    entity_prefab.params = params

    memory_bank = associative_memory.AssociativeMemoryBank(
        sentence_embedder=self._embedder,
    )
    entity = entity_prefab.build(model=self._model, memory_bank=memory_bank)

    if any(e.name == entity.name for e in self.entities):
      logging.info("Entity %s already exists.", entity.name)
      return

    # Check if a pre-loaded memory state was passed in the entity's params.
    memory_state = instance_config.params.get("memory_state")
    if memory_state:
      if self._verbose:
        logging.info(
            "Found pre-loaded memory state for %s. Setting it.", entity.name
        )
      try:
        memory_component = entity.get_component("__memory__")
        memory_component.set_state(memory_state)  # pyrefly: ignore[bad-argument-type]
        if self._verbose:
          logging.info(
              "Successfully set pre-loaded memories for %s.", entity.name
          )
      except (KeyError, TypeError, ValueError) as e:
        logging.error(
            "Error setting pre-loaded memory for %s: %s", entity.name, e
        )

    if state:
      entity.set_state(state)

    self.entities.append(entity)
    self._entity_to_prefab_config[entity.name] = instance_config

    # Update game masters to be aware of the new entity
    for game_master in self.game_masters:
      if hasattr(game_master, "entities"):
        game_master.entities = self.entities

  def play(
      self,
      premise: str | None = None,
      max_steps: int | None = None,
      raw_log: list[Mapping[str, Any]] | None = None,
      checkpoint_path: str | None = None,
      verbose: bool = False,
  ) -> structured_logging.SimulationLog:
    """Run the simulation.

    Args:
      premise: A string to use as the initial premise of the simulation.
      max_steps: The maximum number of steps to run the simulation for.
      raw_log: A list to store the raw log of the simulation. Data in the
        supplied raw_log will be appended with the log from the simulation. If
        None, a new list is created.
      checkpoint_path: The path to save the checkpoints. If None, no checkpoints
        are saved.
      verbose: Whether to print verbose output.

    Returns:
      SimulationLog object with structured data. Use .to_html() for HTML output
      or .to_json() for JSON serialization.
    """

    logging.info("[QuestionnaireSimulation] Starting simulation.")
    if premise is None:
      premise = self._config.default_premise
    if max_steps is None:
      max_steps = self._config.default_max_steps

    if raw_log is None:
      raw_log = self._raw_log
    else:
      self._raw_log = raw_log

    checkpoint_callback = None
    if checkpoint_path:
      checkpoint_callback = functools.partial(
          self.save_checkpoint, checkpoint_path=checkpoint_path
      )

    # Ensure game masters are ordered Initializers first
    initializers = [
        gm
        for gm in self.game_masters
        if self._entity_to_prefab_config[gm.name].role == Role.INITIALIZER
    ]
    other_gms = [
        gm
        for gm in self.game_masters
        if self._entity_to_prefab_config[gm.name].role == Role.GAME_MASTER
    ]
    sorted_game_masters = initializers + other_gms

    try:
      self._engine.run_loop(
          game_masters=sorted_game_masters,
          entities=self.entities,
          premise=premise,
          max_steps=max_steps,
          verbose=verbose,
          log=raw_log,
          checkpoint_callback=checkpoint_callback,
      )
    finally:
      if hasattr(self._engine, "shutdown"):
        self._engine.shutdown()
    logging.info("[QuestionnaireSimulation] Simulation finished.")
    return structured_logging.SimulationLog.from_raw_log(raw_log)

  def save_checkpoint(self, step: int, checkpoint_path: str):
    """Saves the state of all entities at the current step."""
    if not checkpoint_path:
      return

    checkpoint_data = {
        "entities": {},
        "game_masters": {},
    }

    # Save entities
    for entity in self.entities:
      if not isinstance(entity, entity_component.EntityWithComponents):
        continue
      prefab_config = self.get_entity_prefab_config(entity.name)
      if not prefab_config:
        logging.warning("Prefab config not found for entity %s", entity.name)
        continue
      entity_state = entity.get_state()
      safe_params = _json_safe_params(prefab_config.params)
      safe_components = _make_json_serializable(entity_state)
      save_data: dict[str, Any] = {
          "prefab_type": prefab_config.prefab,
          "entity_params": safe_params,
          "components": (
              safe_components if safe_components is not _UNSERIALIZABLE else {}
          ),
      }
      checkpoint_data["entities"][entity.name] = save_data

    # Save game masters
    for gm in self.game_masters:
      if not isinstance(gm, entity_component.EntityWithComponents):
        continue
      prefab_config = self.get_entity_prefab_config(gm.name)
      if not prefab_config:
        logging.warning("Prefab config not found for game master %s", gm.name)
        continue
      gm_state = gm.get_state()
      safe_params = _json_safe_params(prefab_config.params)
      safe_components = _make_json_serializable(gm_state)
      save_data: dict[str, Any] = {
          "prefab_type": prefab_config.prefab,
          "entity_params": safe_params,
          "role": self._entity_to_prefab_config[gm.name].role.name,
          "components": (
              safe_components if safe_components is not _UNSERIALIZABLE else {}
          ),
      }
      checkpoint_data["game_masters"][gm.name] = save_data

    serialized_checkpoint = json.dumps(checkpoint_data, indent=2)
    os.makedirs(checkpoint_path, exist_ok=True)
    checkpoint_file = os.path.join(
        checkpoint_path, f"step_{step}_checkpoint.json"
    )
    tmp_file = f"{checkpoint_file}.tmp"
    try:
      with open(tmp_file, "w", encoding="utf-8") as f:
        f.write(serialized_checkpoint)
      os.replace(tmp_file, checkpoint_file)
      if self._verbose:
        logging.info("Step %s: Saved checkpoint to %s", step, checkpoint_file)
    except OSError as e:
      with contextlib.suppress(OSError):
        if os.path.exists(tmp_file):
          os.remove(tmp_file)
      logging.error("Error saving checkpoint at step %s: %s", step, e)

  def load_from_checkpoint(
      self,
      checkpoint: dict[str, Any],
  ):
    """Loads entity and game master states from an owned checkpoint copy.

    Component setters may retain nested mutable state, and parameter fallback
    may modify dictionaries. Keep both isolated from the caller and other
    restores of the same checkpoint.

    Args:
      checkpoint: the checkpoint data to restore from. A deep copy is taken, so
        the caller's dictionary is never mutated.
    """
    checkpoint = copy.deepcopy(checkpoint)

    # Load entities
    entity_states = checkpoint.get("entities", {})
    for entity_name, state in entity_states.items():
      self._load_entity_from_state(entity_name, state, Role.ENTITY)

    # Load game masters
    gm_states = checkpoint.get("game_masters", {})
    for gm_name, state in gm_states.items():
      role_name = state.get("role")
      try:
        role = (
            Role[role_name]
            if role_name in Role.__members__
            else Role.GAME_MASTER
        )
      except KeyError:
        logging.warning(
            "Invalid role %s for %s, using GAME_MASTER.", role_name, gm_name
        )
        role = Role.GAME_MASTER
      self._load_entity_from_state(gm_name, state, role)

    # Important: Update game masters to be aware of any new entities
    for game_master in self.game_masters:
      if hasattr(game_master, "entities"):
        game_master.entities = self.entities

  def get_raw_log(self) -> list[Mapping[str, Any]]:
    """Get the raw log of the simulation."""
    return copy.deepcopy(self._raw_log)

  def _load_entity_from_state(
      self,
      entity_name: str,
      state: dict[str, Any],
      default_role: Role,
  ):
    """Helper to load a single entity or game master from state."""
    prefab_type = state.get("prefab_type")
    entity_params = state.get("entity_params")
    entity_components_state = state.get("components")

    if not isinstance(prefab_type, str):
      logging.warning("Prefab type is not a string for %s.", entity_name)
      return
    if not prefab_type or prefab_type not in self._config.prefabs:
      logging.warning(
          "Prefab type %s not found for %s.", prefab_type, entity_name
      )
      return
    if entity_params is None or entity_components_state is None:
      logging.warning("Missing params or components state for %s.", entity_name)
      return

    # Non-JSON prefab params (such as Questionnaire objects or extra_components)
    # are omitted from checkpoints, so fall back to the live config on restore.
    original_instance = next(
        (
            cfg
            for cfg in self._config.instances
            if cfg.params.get("name") == entity_name
        ),
        None,
    )
    if original_instance is None:
      original_instance = self.get_entity_prefab_config(entity_name)
    if original_instance is None:
      default_name = self._config.prefabs[prefab_type].params.get("name")
      if default_name == entity_name:
        original_instance = next(
            (
                cfg
                for cfg in self._config.instances
                if "name" not in cfg.params
                and cfg.prefab == prefab_type
                and cfg.role == default_role
            ),
            None,
        )
    if original_instance is not None and original_instance.params:
      entity_params = {**original_instance.params, **entity_params}

    instance_config = prefab_lib.InstanceConfig(
        prefab=prefab_type,
        role=default_role,
        params=entity_params,
    )

    if default_role == Role.ENTITY:
      existing_entity = next(
          (e for e in self.entities if e.name == entity_name), None
      )
      if existing_entity:
        if isinstance(existing_entity, entity_component.EntityWithComponents):
          logging.info(
              "Updating existing entity %s from checkpoint.", entity_name
          )
          existing_entity.set_state(entity_components_state)
      else:
        logging.info("Adding new entity %s from checkpoint.", entity_name)
        self.add_entity(instance_config, state=entity_components_state)
    elif default_role in [Role.GAME_MASTER, Role.INITIALIZER]:
      existing_gm = next(
          (gm for gm in self.game_masters if gm.name == entity_name), None
      )
      if existing_gm:
        if isinstance(existing_gm, entity_component.EntityWithComponents):
          logging.info(
              "Updating existing game master %s from checkpoint.", entity_name
          )
          existing_gm.set_state(entity_components_state)
      else:
        logging.info("Adding new game master %s from checkpoint.", entity_name)
        self.add_game_master(instance_config, state=entity_components_state)
