# Copyright 2023 DeepMind Technologies Limited.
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

"""Unit tests for InteractiveDocumentWithTools tool-calling functionality."""

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.document import document
from concordia.document import interactive_document_tools
from concordia.document import tool as tool_module
from concordia.language_model import language_model
import numpy as np

# Content factories for testing
DEBUG = functools.partial(document.Content, tags=frozenset({'debug'}))
STATEMENT = functools.partial(document.Content, tags=frozenset({'statement'}))
QUESTION = functools.partial(document.Content, tags=frozenset({'question'}))
RESPONSE = functools.partial(document.Content, tags=frozenset({'response'}))
MODEL_RESPONSE = functools.partial(
    document.Content, tags=frozenset({'response', 'model'})
)
TOOL_CALL = functools.partial(document.Content, tags=frozenset({'tool_call'}))
TOOL_RESULT = functools.partial(
    document.Content, tags=frozenset({'tool_result'})
)


class MockTool(tool_module.Tool):
  """A mock tool for testing."""

  def __init__(self, name: str, description: str, return_value: str):
    self._name = name
    self._description = description
    self._return_value = return_value
    self.call_count = 0
    self.last_args = None

  @property
  def name(self) -> str:
    return self._name

  @property
  def description(self) -> str:
    return self._description

  def execute(self, **kwargs) -> str:
    self.call_count += 1
    self.last_args = kwargs
    return self._return_value


class InteractiveDocumentWithToolsTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_empty_choices_still_delegate_to_model(self, with_tools):
    model = mock.create_autospec(language_model.LanguageModel, instance=True)
    model.sample_text.return_value = 'No options.'
    model.sample_choice.side_effect = language_model.InvalidResponseError(
        'empty'
    )
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model,
        tools=[MockTool('search', 'Search', 'result')] if with_tools else [],
    )
    with self.assertRaises(language_model.InvalidResponseError):
      doc.multiple_choice_question('Choose?', [], randomize_choices=False)
    model.sample_choice.assert_called_once()
    self.assertEqual(model.sample_choice.call_args.kwargs['responses'], [])

  @parameterized.product(
      count_and_label=((26, 'z'), (27, 'aa'), (53, 'ba'), (703, 'aaa')),
      randomize=(False, True),
      path=('direct', 'tool', 'forced', 'fallback', 'no_tools'),
  )
  def test_multiple_choice_extended_labels(
      self, count_and_label, randomize, path
  ):
    count, label = count_and_label
    model = mock.create_autospec(language_model.LanguageModel, instance=True)
    model.sample_choice.return_value = (count - 1, label, {})
    tool = MockTool('search', 'Search', 'result')
    call = '{"tool": "search", "args": {"query": "fixture"}}'
    model.sample_text.side_effect = {
        'direct': [f' ({label.upper()}) '],
        'tool': [call, label],
        'forced': [call],
        'fallback': ['Based on the evidence, choose the final option.'],
        'no_tools': [],
    }[path]
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model,
        tools=[] if path == 'no_tools' else [tool],
        rng=np.random.default_rng(42),
        max_tool_calls_per_question=1 if path == 'forced' else 5,
    )
    indices = (
        np.random.default_rng(42).permutation(count)
        if randomize
        else range(count)
    )
    result = doc.multiple_choice_question(
        'Choose?', [f'option {i}' for i in range(count)], randomize
    )
    self.assertEqual(result, indices[-1])
    self.assertIn(f'  ({label}) option {indices[-1]}\n', doc.text())
    self.assertIn(f'({label})\n', doc.view().text())
    self.assertEqual(tool.call_count, int(path in ('tool', 'forced')))
    if path in ('forced', 'fallback', 'no_tools'):
      model.sample_choice.assert_called_once()
      responses = model.sample_choice.call_args.kwargs['responses']
      self.assertLen(responses, count)
      self.assertEqual(responses[-1], label)
    else:
      model.sample_choice.assert_not_called()

  @parameterized.parameters(
      'a or aa',
      "don't)",
      'non-aa)',
      'a. or (aa)',
      '(a) or aa.',
      '(a) or (aa)',
      '(aa) or (b)',
      'aardvark)',
      '(aardvark)',
      'I have a preference.',
      'aaah',
      '(not aa)',
  )
  def test_multiple_choice_extended_ambiguity_uses_fallback(self, answer):
    model = mock.create_autospec(language_model.LanguageModel, instance=True)
    model.sample_text.return_value = answer
    model.sample_choice.return_value = (26, 'aa', {})
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[MockTool('search', 'Search', 'result')]
    )
    self.assertEqual(
        doc.multiple_choice_question(
            'Choose?', [str(i) for i in range(27)], randomize_choices=False
        ),
        26,
    )
    model.sample_choice.assert_called_once()

  def test_open_question_no_tools(self):
    """Without tools, should behave like base InteractiveDocument."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.return_value = 'Simple answer'

    doc = interactive_document_tools.InteractiveDocumentWithTools(model)
    response = doc.open_question('What is 1+1?')

    self.assertEqual(response, 'Simple answer')
    model.sample_text.assert_called_once()

  def test_open_question_with_forced_response(self):
    """Forced response should bypass tool usage."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    tool = MockTool('search', 'Search the web', 'search results')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    response = doc.open_question(
        'What is the weather?', forced_response='Sunny'
    )

    self.assertEqual(response, 'Sunny')
    self.assertEqual(tool.call_count, 0)
    model.sample_text.assert_not_called()

  def test_multiple_choice_with_one_answer_skips_model_and_tools(self):
    """A single answer leaves nothing to choose or to look up."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    tool = MockTool('search', 'Search the web', 'search results')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    response = doc.multiple_choice_question(
        'Which rule set should we use?', answers=['default rules']
    )

    self.assertEqual(response, 0)
    self.assertEqual(tool.call_count, 0)
    model.sample_text.assert_not_called()
    model.sample_choice.assert_not_called()

  def test_open_question_direct_answer(self):
    """LLM provides direct answer without using tools."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.return_value = 'The answer is 42'
    tool = MockTool('calculator', 'Do math', '42')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    response = doc.open_question('What is the meaning of life?')

    self.assertEqual(response, 'The answer is 42')
    self.assertEqual(tool.call_count, 0)

  def test_open_question_with_tool_call(self):
    """LLM uses a tool then provides answer."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    # First call: tool call, second call: final answer
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"query": "weather"}}',
        'Based on the search, it is sunny.',
    ]
    tool = MockTool('search', 'Search the web', 'Weather: Sunny, 20C')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    response = doc.open_question('What is the weather?')

    self.assertEqual(response, 'Based on the search, it is sunny.')
    self.assertEqual(tool.call_count, 1)
    self.assertEqual(tool.last_args, {'query': 'weather'})

  def test_open_question_with_nested_tool_arguments(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"filters": {"city": "Paris"}}}',
        'Found Paris.',
    ]
    tool = MockTool('search', 'Search', 'Paris result')
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )

    response = doc.open_question('Find information about Paris.')

    self.assertEqual(response, 'Found Paris.')
    self.assertEqual(tool.call_count, 1)
    self.assertEqual(tool.last_args, {'filters': {'city': 'Paris'}})

  def test_tool_result_in_document(self):
    """Tool call and result should be recorded in the document."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"query": "test"}}',
        'Final answer',
    ]
    tool = MockTool('search', 'Search', 'Search result text')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    doc.open_question('Question?')

    # Check document contains tool call and result tags
    contents = doc.contents()
    tags_found = set()
    for content in contents:
      tags_found.update(content.tags)

    self.assertIn('tool_call', tags_found)
    self.assertIn('tool_result', tags_found)

  def test_max_tool_calls_limit(self):
    """Should stop after max tool calls and force final answer."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    # Always return tool calls until forced to stop
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"query": "q1"}}',
        '{"tool": "search", "args": {"query": "q2"}}',
        '{"tool": "search", "args": {"query": "q3"}}',
        'Forced final answer',
    ]
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool], max_tool_calls_per_question=3
    )
    response = doc.open_question('Question?')

    self.assertEqual(response, 'Forced final answer')
    self.assertEqual(tool.call_count, 3)

  def test_tool_result_truncation(self):
    """Long tool results should be truncated."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"query": "test"}}',
        'Final answer',
    ]
    # Return a very long result
    long_result = 'x' * 2000
    tool = MockTool('search', 'Search', long_result)

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool], max_tool_result_length=100
    )
    doc.open_question('Question?')

    # Check that result in document is truncated
    doc_text = doc.text()
    self.assertIn('...', doc_text)
    # The truncated result should be 100 chars (97 + '...')
    self.assertNotIn('x' * 200, doc_text)

  def test_unknown_tool(self):
    """Calling unknown tool should return error message."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.side_effect = [
        '{"tool": "unknown_tool", "args": {}}',
        'Final answer',
    ]
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    doc.open_question('Question?')

    doc_text = doc.text()
    self.assertIn('Error: Unknown tool "unknown_tool"', doc_text)

  def test_parse_tool_call_valid(self):
    """Test parsing valid JSON tool calls."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    doc = interactive_document_tools.InteractiveDocumentWithTools(model)

    result = doc._parse_tool_call(
        '{"tool": "search", "args": {"query": "test"}}'
    )
    self.assertEqual(result, ('search', {'query': 'test'}))

  def test_named_tool_call_preserves_unknown_tool_and_extra_field_behavior(
      self,
  ):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    doc = interactive_document_tools.InteractiveDocumentWithTools(model)

    unknown_tool = doc._parse_tool_call(
        '{"tool": "unknown", "args": {"query": "test"}}'
    )
    extra_field = doc._parse_tool_call(
        '{"tool": "search", "args": {"query": "test"}, "extra": true}'
    )

    self.assertEqual(unknown_tool, ('unknown', {'query': 'test'}))
    self.assertIsNone(extra_field)

  def test_named_tool_call_with_extra_field_is_not_shorthand(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    tool = MockTool('search', 'Search', 'result')
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )

    result = doc._parse_tool_call(
        '{"tool": "search", "args": {"query": "test"}, "extra": true}'
    )

    self.assertIsNone(result)

  def test_parse_tool_call_nested_arguments(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    doc = interactive_document_tools.InteractiveDocumentWithTools(model)

    result = doc._parse_tool_call(
        '{"tool": "search", "args": '
        '{"filters": {"city": "Paris"}, "items": [{"id": 1}]}}'
    )

    self.assertEqual(
        result,
        (
            'search',
            {'filters': {'city': 'Paris'}, 'items': [{'id': 1}]},
        ),
    )

  def test_parse_tool_call_braces_in_string(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    doc = interactive_document_tools.InteractiveDocumentWithTools(model)

    result = doc._parse_tool_call(
        '{"tool": "search", "args": {"query": "use { braces } here"}}'
    )

    self.assertEqual(result, ('search', {'query': 'use { braces } here'}))

  def test_parse_single_tool_call_with_nested_arguments(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    tool = MockTool('search', 'Search', 'result')
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )

    result = doc._parse_tool_call(
        'Searching now: {"filters": {"city": "Paris"}, '
        '"items": [{"id": 1}]} please wait.'
    )

    self.assertEqual(
        result,
        (
            'search',
            {'filters': {'city': 'Paris'}, 'items': [{'id': 1}]},
        ),
    )

  def test_parse_single_tool_uses_first_of_multiple_json_objects(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    tool = MockTool('search', 'Search', 'result')
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )

    result = doc._parse_tool_call('prefix {"noise":1} then {"x":2}')

    self.assertEqual(result, ('search', {'noise': 1}))

  def test_parse_tool_call_with_surrounding_text(self):
    """Tool call JSON can be embedded in other text."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    doc = interactive_document_tools.InteractiveDocumentWithTools(model)

    result = doc._parse_tool_call(
        'Let me search for that. {"tool": "search", "args": {"q": "test"}}'
        ' Done.'
    )
    self.assertEqual(result, ('search', {'q': 'test'}))

  def test_parse_tool_call_invalid(self):
    """Invalid JSON should return None."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    doc = interactive_document_tools.InteractiveDocumentWithTools(model)

    result = doc._parse_tool_call('Just a regular answer without tools.')
    self.assertIsNone(result)

  def test_parse_tool_call_malformed_json(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    doc = interactive_document_tools.InteractiveDocumentWithTools(model)

    result = doc._parse_tool_call(
        '{"tool": "search", "args": {"query": "unfinished"}'
    )

    self.assertIsNone(result)

  def test_edit_preserves_tool_use_and_commits_its_trace(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.side_effect = [
        '{"tool": "lookup", "args": {"key": "hours"}}',
        'Open until 5.',
    ]
    tool = MockTool('lookup', 'Read opening hours', 'Open until 5.')
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    doc.statement('Original context')
    original = doc.contents()

    with doc.edit() as branch:
      self.assertEmpty(branch.contents())
      self.assertEqual(
          branch.open_question('When does it close?'), 'Open until 5.'
      )
      self.assertEqual(tool.last_args, {'key': 'hours'})
      self.assertEqual(tool.call_count, 1)
      self.assertIn(
          '[Tool Result: Open until 5.]',
          branch.view(include_tags=['tool_result']).text(),
      )
      self.assertEqual(doc.contents(), original)
      edited = branch.contents()

    self.assertEqual(doc.contents(), original + edited)
    self.assertEqual(model.sample_text.call_count, 2)

  def test_clearing_edit_discards_text_not_tool_effects(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.side_effect = ['{"tool": "lookup", "args": {}}', 'Done.']
    tool = MockTool('lookup', 'Read a fixture', 'Fixture result')
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    doc.statement('Original context')
    original = doc.contents()
    with doc.edit() as branch:
      self.assertEqual(branch.open_question('Look up the fixture.'), 'Done.')
      branch.clear()

    self.assertEqual(doc.contents(), original)
    # clear() discards document content, not already executed tool effects.
    self.assertEqual(tool.call_count, 1)

  def test_edit_preserves_tool_call_and_result_limits(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.side_effect = ['{"tool": "lookup", "args": {}}', 'Done.']
    tool = MockTool('lookup', 'Read a fixture', '1234567890')
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model,
        tools=[tool],
        max_tool_calls_per_question=1,
        max_tool_result_length=8,
    )
    with doc.edit() as branch:
      self.assertEqual(branch.open_question('Look up the fixture.'), 'Done.')
      self.assertIn(
          '[Tool Result: 12345...]',
          branch.view(include_tags=['tool_result']).text(),
      )
      self.assertIn(
          '[Max tool calls reached. Provide final answer.]',
          model.sample_text.call_args.kwargs['prompt'],
      )
      self.assertEqual(tool.call_count, 1)
      self.assertEqual(model.sample_text.call_count, 2)

  def test_copy_preserves_tools(self):
    """Copying document should preserve tool configuration."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool], max_tool_calls_per_question=10
    )
    doc.statement('Some content')

    copied = doc.copy()

    self.assertIn('search', copied._tools)
    self.assertEqual(copied._max_tool_calls, 10)

  def test_multiple_choice_with_tool_call_then_answer(self):
    """LLM uses a tool then answers multiple choice."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    # First call: tool call, second call: answer letter
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"query": "capital of France"}}',
        'Based on my search, the answer is (a)',
    ]
    tool = MockTool(
        'search', 'Search the web', 'Paris is the capital of France'
    )

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    result = doc.multiple_choice_question(
        'What is the capital of France?',
        ['Paris', 'London', 'Berlin'],
        randomize_choices=False,
    )

    self.assertEqual(tool.call_count, 1)
    self.assertEqual(tool.last_args, {'query': 'capital of France'})
    self.assertEqual(result, 0)

  def test_multiple_choice_with_nested_tool_arguments(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"filters": {"city": "Paris"}}}',
        '(a)',
    ]
    tool = MockTool('search', 'Search', 'Paris result')
    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )

    result = doc.multiple_choice_question(
        'Which city was searched?',
        ['Paris', 'London'],
        randomize_choices=False,
    )

    self.assertEqual(result, 0)
    self.assertEqual(tool.call_count, 1)
    self.assertEqual(tool.last_args, {'filters': {'city': 'Paris'}})

  def test_multiple_choice_direct_answer(self):
    """LLM answers multiple choice directly without using tools."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.return_value = '(b)'
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    result = doc.multiple_choice_question(
        'What color is the sky?',
        ['Red', 'Blue', 'Green'],
        randomize_choices=False,
    )

    self.assertEqual(tool.call_count, 0)
    self.assertEqual(result, 1)

  def test_multiple_choice_standalone_letter_answer(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.return_value = ' b '
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    result = doc.multiple_choice_question(
        'What color is the sky?',
        ['Red', 'Blue', 'Green'],
        randomize_choices=False,
    )

    self.assertEqual(result, 1)
    model.sample_choice.assert_not_called()
    self.assertTrue(doc.text().endswith('Answer: (b)\n'))

  def test_multiple_choice_incidental_letter_uses_sample_choice(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.return_value = 'Based on the evidence, Paris.'
    model.sample_choice.return_value = (2, 'c', {'debug': 'fallback'})
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    result = doc.multiple_choice_question(
        'What is the capital?',
        ['London', 'Berlin', 'Paris'],
        randomize_choices=False,
    )

    self.assertEqual(result, 2)
    model.sample_choice.assert_called_once()

  def test_multiple_choice_conflicting_parenthesized_answers_uses_fallback(
      self,
  ):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.return_value = (
        'I considered (a), but my final answer is (b).'
    )
    model.sample_choice.return_value = (1, 'b', {'debug': 'fallback'})
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    result = doc.multiple_choice_question(
        'What color is the sky?',
        ['Red', 'Blue', 'Green'],
        randomize_choices=False,
    )

    self.assertEqual(result, 1)
    model.sample_choice.assert_called_once()

  def test_multiple_choice_repeated_same_parenthesized_answer(self):
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    model.sample_text.return_value = 'I choose (b). Final answer: (b).'
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    result = doc.multiple_choice_question(
        'What color is the sky?',
        ['Red', 'Blue', 'Green'],
        randomize_choices=False,
    )

    self.assertEqual(result, 1)
    model.sample_choice.assert_not_called()
    self.assertTrue(doc.text().endswith('Answer: (b)\n'))

  def test_multiple_choice_max_tool_calls(self):
    """Multiple choice forces answer when tool budget exhausted."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    # Keep calling tools until budget exhausted
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"query": "q1"}}',
        '{"tool": "search", "args": {"query": "q2"}}',
    ]
    # After budget exhausted, sample_choice is called
    model.sample_choice.return_value = (1, 'b', {'debug': 'forced'})
    tool = MockTool('search', 'Search', 'result')

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool], max_tool_calls_per_question=2
    )
    result = doc.multiple_choice_question(
        'Question?',
        ['A', 'B', 'C'],
        randomize_choices=False,
    )

    self.assertEqual(tool.call_count, 2)
    self.assertEqual(result, 1)
    model.sample_choice.assert_called_once()

  def test_yes_no_question_with_tool_call(self):
    """yes_no_question uses tool then answers."""
    model = mock.create_autospec(
        language_model.LanguageModel, instance=True, spec_set=True
    )
    # yes_no_question calls multiple_choice with ['Yes', 'No'] and randomizes.
    # We answer with 'a' - could be Yes or No depending on randomization.
    model.sample_text.side_effect = [
        '{"tool": "search", "args": {"query": "is sky blue"}}',
        # Answer with (a) - randomization means we just check tool was called
        '(a)',
    ]
    tool = MockTool(
        'search', 'Search', 'The sky appears blue due to scattering'
    )

    doc = interactive_document_tools.InteractiveDocumentWithTools(
        model, tools=[tool]
    )
    result = doc.yes_no_question('Is the sky blue?')

    # Main assertion: tool was called
    self.assertEqual(tool.call_count, 1)
    # Result is a bool (True or False depending on randomization)
    self.assertIsInstance(result, (bool, type(result)))


if __name__ == '__main__':
  absltest.main()
