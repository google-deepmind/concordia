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

"""Tests for name_matching."""

from absl.testing import absltest
from absl.testing import parameterized
from concordia.utils import name_matching


class StartsWithNameTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='colon', text='Bob: hi', name='Bob', expected=True),
      dict(testcase_name='dashes', text='Bob -- hi', name='Bob', expected=True),
      dict(testcase_name='whole_text', text='Bob', name='Bob', expected=True),
      dict(
          testcase_name='longer_name',
          text='Bobby: hi',
          name='Bob',
          expected=False,
      ),
      dict(
          testcase_name='trailing_period',
          text='Sam K.: hi',
          name='Sam K.',
          expected=True,
      ),
      dict(
          testcase_name='not_at_start',
          text='Hi Bob: hi',
          name='Bob',
          expected=False,
      ),
  )
  def test_starts_with_name(self, text, name, expected):
    self.assertEqual(name_matching.starts_with_name(text, name), expected)


class FindMentionedNameTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='longest_wins',
          text='What would Ana Lopez do next?',
          names=['Ana', 'Ana Lopez'],
          expected='Ana Lopez',
      ),
      dict(
          testcase_name='shorter_name_alone',
          text='What would Ana do next?',
          names=['Ana', 'Ana Lopez'],
          expected='Ana',
      ),
      dict(
          testcase_name='trailing_period',
          text='What would Robert Smith Jr. do next?',
          names=['Robert Smith Jr.'],
          expected='Robert Smith Jr.',
      ),
      dict(
          testcase_name='not_inside_a_word',
          text='What would Bobby do next?',
          names=['Bob'],
          expected=None,
      ),
      dict(
          testcase_name='tie_keeps_order',
          text='Alice and Carol',
          names=['Carol', 'Alice'],
          expected='Carol',
      ),
      dict(
          testcase_name='no_names',
          text='What next?',
          names=[],
          expected=None,
      ),
  )
  def test_find_mentioned_name(self, text, names, expected):
    self.assertEqual(name_matching.find_mentioned_name(text, names), expected)


if __name__ == '__main__':
  absltest.main()
