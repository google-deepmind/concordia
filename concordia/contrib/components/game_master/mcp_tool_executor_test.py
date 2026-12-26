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

"""Tests for the MCPToolExecutor component."""

import json
from typing import Any
import unittest

from concordia.agents import entity_agent
from concordia.associative_memory import basic_associative_memory
from concordia.components.agent import memory as memory_component
from concordia.contrib.components.game_master import mcp_tool_executor
from concordia.language_model import no_language_model
from concordia.typing import entity
from concordia.typing import entity_component
import numpy as np


def _embedder(text: str) -> np.ndarray:
  del text
  return np.ones(1, dtype=np.float32)


class _StubModel(no_language_model.NoLanguageModel):
  """Returns a fixed response or raises, while recording prompts."""

  def __init__(self, response: str = '', error: Exception | None = None):
    super().__init__()
    self._response = response
    self._error = error
    self.prompts: list[str] = []

  def sample_text(self, prompt: str, **kwargs: Any) -> str:
    del kwargs
    self.prompts.append(prompt)
    if self._error is not None:
      raise self._error
    return self._response


class _NoOpAct(entity_component.ActingComponent):

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    del context, action_spec
    return ''

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    del state


class _FailingMemory(memory_component.AssociativeMemory):
  """AssociativeMemory subclass that raises when adding entries."""

  def add(self, text: str) -> None:
    del text
    raise RuntimeError('memory write failed')


def _build_executor(
    model: _StubModel,
    memory: memory_component.AssociativeMemory | None = None,
    pre_act_label: str = 'MCP Tool Executor',
) -> tuple[
    mcp_tool_executor.MCPToolExecutor, memory_component.AssociativeMemory
]:
  if memory is None:
    bank = basic_associative_memory.AssociativeMemoryBank(
        sentence_embedder=_embedder,
    )
    memory = memory_component.AssociativeMemory(memory_bank=bank)
  executor = mcp_tool_executor.MCPToolExecutor(
      model=model,
      pre_act_label=pre_act_label,
  )
  entity_agent.EntityAgent(
      'GM',
      _NoOpAct(),
      {
          memory_component.DEFAULT_MEMORY_COMPONENT_KEY: memory,
          'tool_executor': executor,
      },
  )
  return executor, memory


class MCPToolExecutorTest(unittest.TestCase):

  def test_ignores_events_without_tool_request_patterns(self):
    model = _StubModel(
        response='{"tool": "read_file", "arguments": {"path": "/tmp/a.txt"}}'
    )
    executor, memory = _build_executor(model)

    executor.update_after_event('Alice waved hello to Bob.')

    self.assertEqual(model.prompts, [])
    self.assertEqual(
        executor.get_pre_act_value(),
        'MCP Tool Executor: No tools executed yet.',
    )
    self.assertEqual(list(memory.get_all_memories_as_text()), [])

  def test_executes_tool_and_records_result_and_memory(self):
    model = _StubModel(
        response='{"tool": "read_file", "arguments": {"path": "/tmp/a.txt"}}'
    )
    executor, memory = _build_executor(model)

    executor.update_after_event('Alice wants to read file /tmp/a.txt.')
    memory.update()

    self.assertEqual(len(model.prompts), 1)
    pre_act = executor.get_pre_act_value()
    self.assertIn("Tool 'read_file' executed with args", pre_act)
    self.assertIn('/tmp/a.txt', pre_act)
    memories = list(memory.get_all_memories_as_text())
    self.assertEqual(len(memories), 1)
    self.assertIn("Tool 'read_file' returned:", memories[0])

  def test_missing_or_null_arguments_default_to_empty_dict(self):
    for response in (
        '{"tool": "list_directory"}',
        '{"tool": "list_directory", "arguments": null}',
    ):
      with self.subTest(response=response):
        executor, memory = _build_executor(_StubModel(response=response))

        executor.update_after_event('Please call tool to list directory.')
        memory.update()

        state: Any = executor.get_state()
        results = state['tool_results']
        self.assertEqual(len(results), 1)
        self.assertNotIn('error', results[0])
        self.assertEqual(
            results[0]['result'],
            "Tool 'list_directory' executed with args {}",
        )

  def test_extracts_fenced_json_case_insensitively_with_surrounding_text(self):
    response = (
        'Here is the extracted request:\n'
        '```JSON\n'
        '{"tool": "get_file_info", "arguments": {"path": "/tmp/b.txt"}}\n'
        '```\n'
        'Done.'
    )
    executor, memory = _build_executor(_StubModel(response=response))

    executor.update_after_event('Please get file info for /tmp/b.txt.')
    memory.update()

    state: Any = executor.get_state()
    results = state['tool_results']
    self.assertEqual(len(results), 1)
    self.assertEqual(results[0]['tool'], 'get_file_info')
    self.assertIn('/tmp/b.txt', results[0]['result'])

  def test_ignores_invalid_non_dict_and_empty_tool_responses(self):
    responses = (
        'not json at all',
        '["read_file"]',
        '"read_file"',
        'null',
        '42',
        '{"tool": null}',
        '{"tool": "   "}',
        '{"tool": 123}',
    )
    for response in responses:
      with self.subTest(response=response):
        executor, memory = _build_executor(_StubModel(response=response))

        executor.update_after_event('Please use tool on /tmp/c.txt.')
        memory.update()

        self.assertEqual(executor.get_state(), {'tool_results': []})
        self.assertEqual(list(memory.get_all_memories_as_text()), [])

  def test_handles_model_error_gracefully(self):
    model = _StubModel(error=RuntimeError('API timeout'))
    executor, memory = _build_executor(model)

    executor.update_after_event('Please use tool now.')
    memory.update()

    self.assertEqual(executor.get_state(), {'tool_results': []})
    self.assertEqual(list(memory.get_all_memories_as_text()), [])

  def test_records_error_when_memory_add_fails(self):
    bank = basic_associative_memory.AssociativeMemoryBank(
        sentence_embedder=_embedder,
    )
    failing_memory = _FailingMemory(memory_bank=bank)
    model = _StubModel(
        response='{"tool": "read_file", "arguments": {"path": "/tmp/a.txt"}}'
    )
    executor, _ = _build_executor(model, memory=failing_memory)

    executor.update_after_event('Please read file /tmp/a.txt.')

    state: Any = executor.get_state()
    self.assertEqual(
        state['tool_results'],
        [{'tool': 'read_file', 'error': 'memory write failed'}],
    )

  def test_state_round_trip_is_json_safe_and_isolated(self):
    model = _StubModel(
        response='{"tool": "read_file", "arguments": {"path": "/tmp/a.txt"}}'
    )
    executor, _ = _build_executor(model)
    executor.update_after_event('Please read file /tmp/a.txt.')

    snapshot: Any = executor.get_state()
    serialized = json.loads(json.dumps(snapshot))
    snapshot['tool_results'][0]['tool'] = 'mutated'

    state_after: Any = executor.get_state()
    self.assertEqual(state_after['tool_results'][0]['tool'], 'read_file')

    restored, _ = _build_executor(_StubModel())
    restored.set_state(serialized)
    serialized['tool_results'][0]['tool'] = 'mutated_after_restore'

    restored_state: Any = restored.get_state()
    self.assertEqual(restored_state['tool_results'][0]['tool'], 'read_file')
    self.assertIn('read_file', restored.get_pre_act_value())

  def test_set_state_handles_legacy_none_and_empty_state(self):
    model = _StubModel(
        response='{"tool": "read_file", "arguments": {"path": "/tmp/a.txt"}}'
    )
    executor, _ = _build_executor(model)
    executor.update_after_event('Please read file /tmp/a.txt.')

    executor.set_state(None)  # pyrefly: ignore[bad-argument-type]
    self.assertEqual(executor.get_state(), {'tool_results': []})

    executor.update_after_event('Please read file /tmp/a.txt.')
    executor.set_state({})
    self.assertEqual(executor.get_state(), {'tool_results': []})

  def test_set_state_rejects_non_sequence_tool_results(self):
    executor, _ = _build_executor(_StubModel())

    with self.assertRaises(ValueError):
      executor.set_state({'tool_results': 'not-a-sequence'})

  def test_set_state_rejects_non_mapping_tool_result_entry(self):
    executor, _ = _build_executor(_StubModel())

    with self.assertRaises(ValueError):
      executor.set_state({'tool_results': ['not-a-mapping']})


if __name__ == '__main__':
  unittest.main()
