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
"""Functional tests of the local player interface, without model calls."""

from concurrent import futures
import contextlib
import http.client
import json
import pathlib
import tempfile
import threading
import time
import urllib.parse

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
from examples.concordia_island import human_player
from examples.concordia_island.ui.world3d import make_island_world
from examples.concordia_island.ui.world3d import play_server


class PlayServerTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    directory = tempfile.TemporaryDirectory()
    cls.addClassCleanup(directory.cleanup)
    cls.atlas = pathlib.Path(
        make_island_world.export_island_atlas(
            make_island_world.ATLAS_ID,
            directory.name,
            seed=flags.FLAGS['island_seed'].default,
        )
    )
    population = (
        pathlib.Path(__file__).parents[2]
        / 'personas/populations/concordia_island_100'
    )
    cls.persona = json.loads(
        (population / 'debra_white_persona.json').read_bytes()
    )

  def setUp(self):
    super().setUp()
    self.session = human_player.Session(
        name=self.persona['name'],
        bio=self.persona['original_backstory'],
        memories=self.persona['memories'],
    )
    self.server = play_server.create_server(self.session, self.atlas, port=0)
    self.addCleanup(self.server.server_close)
    thread = threading.Thread(target=self.server.serve_forever, args=(0.01,))
    thread.start()
    self.addCleanup(thread.join)
    self.addCleanup(self.server.shutdown)
    self.addCleanup(self.session.close)
    self.headers = {
        'Origin': f'http://127.0.0.1:{self.server.server_port}',
        'Content-Type': 'application/json',
    }

  def _request(self, path, body=None, headers=None):
    with contextlib.closing(
        http.client.HTTPConnection(*self.server.server_address, timeout=5)
    ) as client:
      method = 'GET' if body is None else 'POST'
      client.request(method, path, body, headers or {})
      with client.getresponse() as response:
        self.assertEqual('no-store', response.getheader('Cache-Control'))
        if response.status == 302:
          self.assertEqual(
              play_server.play_path(self.session.name),
              response.getheader('Location'),
          )
        return response.status, response.read()

  @parameterized.parameters('/', '/index.html', '/?play=someone_else')
  def test_redirects_to_selected_player(self, path):
    self.assertEqual(302, self._request(path)[0])

  def test_game_uses_world_viewer(self):
    query = urllib.parse.urlencode({
        'atlas': make_island_world.ATLAS_ID,
        'run': 'play',
        'play': self.persona['name'],
    })
    status, contents = self._request(f'/?{query}')
    self.assertEqual(200, status)
    page = pathlib.Path(__file__).with_name('index.html')
    self.assertEqual(page.read_text(encoding='utf-8'), contents.decode('utf-8'))

  def test_atlas(self):
    self.assertEqual(
        (200, self.atlas.read_bytes()), self._request(f'/{self.atlas.name}')
    )

  @parameterized.parameters(
      '/play.html',
      '/play_server.py',
      '/api/agent_memories',
      '/api/play/memories?agent=someone_else',
      '/history_other.json',
  )
  def test_no_replay_or_directory_access(self, path):
    self.assertEqual(404, self._request(path)[0])

  def test_player_state(self):
    self.assertEqual('127.0.0.1', self.server.server_address[0])
    status, body = self._request('/api/play/status')
    self.assertEqual(200, status)
    state = json.loads(body)
    self.assertEqual(self.session.snapshot(), state)
    self.assertEqual(self.persona['name'], state['player']['name'])
    self.assertEqual(self.persona['memories'], state['player']['memories'])

  def test_player_memories(self):
    status, body = self._request('/api/play/memories')
    self.assertEqual(200, status)
    self.assertEqual({'memories': self.persona['memories']}, json.loads(body))

  def test_history_tracks_the_current_scene(self):
    self.session.set_scene('', {self.session.name: self.persona['home_place']})
    status, body = self._request('/history_play.json')
    self.assertEqual(200, status)
    history = json.loads(body)
    self.assertEqual(self.session.history(), history)
    self.assertNotEmpty(history['ticks'])
    self.assertNotIn('memories', history['agents'][self.session.name])
    self.session.set_scene(
        '',
        {self.session.name: self.persona['work_place']},
        tick=history['current_tick'] + 1,
    )
    _, updated = self._request('/history_play.json?t=now')
    tick = json.loads(updated)['ticks'][-1]
    self.assertEqual(
        self.persona['work_place'], tick['agents'][self.session.name][0]
    )

  def test_auto_sim_requires_a_boolean(self):
    status, _ = self._request(
        '/api/play/auto_sim', b'{"enabled":"false"}', self.headers
    )
    self.assertEqual(400, status)
    self.assertFalse(self.session.snapshot()['auto_sim'])

  def test_keep_manual_control(self):
    status, body = self._request(
        '/api/play/auto_sim', b'{"enabled":false}', self.headers
    )
    self.assertEqual(200, status)
    self.assertEqual(self.session.snapshot(), json.loads(body))
    self.assertFalse(json.loads(body)['auto_sim'])

  def test_auto_sim_requires_a_configured_agent(self):
    status, body = self._request(
        '/api/play/auto_sim', b'{"enabled":true}', self.headers
    )
    self.assertEqual(409, status)
    self.assertIn('Auto-Sim', json.loads(body)['error'])
    self.assertFalse(self.session.snapshot()['auto_sim'])

  @parameterized.parameters(({'Origin': 'null'},), ({'Host': 'example.org'},))
  def test_wrong_origin_or_host(self, headers):
    self.assertEqual(403, self._request('/api/play/status', headers=headers)[0])

  @parameterized.parameters('/api/play/submit', '/api/play/auto_sim')
  def test_origin_required_to_post(self, path):
    status, _ = self._request(path, b'{}', {'Content-Type': 'application/json'})
    self.assertEqual(403, status)

  def test_json_content_type_required(self):
    headers = {**self.headers, 'Content-Type': 'text/plain'}
    status, _ = self._request('/api/play/submit', b'{}', headers)
    self.assertEqual(415, status)

  def test_session_failure_keeps_server_details_private(self):
    self.session.close(FileNotFoundError(str(self.atlas)))
    status, body = self._request('/api/play/status')
    self.assertEqual(200, status)
    self.assertEqual('error', json.loads(body)['status'])
    self.assertNotIn(str(self.atlas).encode(), body)

  @parameterized.named_parameters(
      ('empty', b'{}', 400),
      ('malformed', b'{', 400),
      ('boolean_id', b'{"turn_id":true,"action":"Go home"}', 400),
      ('blank', b'{"turn_id":1,"action":" "}', 400),
      ('oversize', b' ' * 32769, 413),
  )
  def test_invalid_post(self, body, expected):
    status, error = self._request('/api/play/submit', body, self.headers)
    self.assertEqual(expected, status)
    self.assertNotEmpty(json.loads(error)['error'])

  @parameterized.parameters('action', 'dialogue')
  def test_submit_once(self, kind):
    with futures.ThreadPoolExecutor() as pool:
      pending = pool.submit(self.session.request, kind, 'What do you do?')
      try:
        deadline = time.monotonic() + 5
        while not self.session.snapshot()['turn']:
          self.assertLess(time.monotonic(), deadline)
          time.sleep(0.01)
        status, body = self._request('/api/play/turn')
        self.assertEqual(200, status)
        turn = json.loads(body)['turn']
        self.assertEqual(kind, turn['kind'])
        action = f'Walk to {self.persona["work_place"]}.'
        payload = json.dumps({'turn_id': turn['turn_id'], 'action': action})
        submitted = self._request('/api/play/submit', payload, self.headers)
        self.assertEqual(200, submitted[0])
        self.assertEqual(action, pending.result(timeout=5))
        repeated = self._request('/api/play/submit', payload, self.headers)
        self.assertEqual(409, repeated[0])
      finally:
        self.session.close()


if __name__ == '__main__':
  absltest.main()
