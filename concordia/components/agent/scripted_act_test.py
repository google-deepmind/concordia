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

"""Tests for ScriptedActComponent."""

from absl.testing import absltest
from absl.testing import parameterized
from concordia.agents import entity_agent
from concordia.components.agent import scripted_act
from concordia.language_model import no_language_model
from concordia.typing import entity as entity_lib


class ScriptedActComponentTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='json_template',
          call_to_action='What does {name} say? Answer as {"speech": "..."}',
          expected_prompt='What does Alice say? Answer as {"speech": "..."}',
      ),
      dict(
          testcase_name='other_placeholder',
          call_to_action='Use {braces} freely, {name}.',
          expected_prompt='Use {braces} freely, Alice.',
      ),
      dict(
          testcase_name='unbalanced_brace',
          call_to_action='A stray } brace',
          expected_prompt='A stray } brace',
      ),
  )
  def test_call_to_action_with_braces(self, call_to_action, expected_prompt):
    component = scripted_act.ScriptedActComponent(
        model=no_language_model.NoLanguageModel(),
        script=[{'name': 'Alice', 'line': 'hello there'}],
    )
    logs = []
    component.set_logging_channel(logs.append)
    agent = entity_agent.EntityAgent('Alice', act_component=component)

    action = agent.act(
        entity_lib.free_action_spec(call_to_action=call_to_action)
    )

    self.assertEqual(action, 'Alice hello there')
    self.assertIn(expected_prompt, '\n'.join(logs[0]['Prompt']))


if __name__ == '__main__':
  absltest.main()
