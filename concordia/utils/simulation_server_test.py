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

"""Tests for SimulationServer covering loopback binding, SSE queues, and HTTP endpoints."""

import io
import json
import queue
import socket
import time
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from absl.testing import parameterized
from concordia.environment import step_controller as step_controller_lib
from concordia.utils import operation_service
from concordia.utils import simulation_server


class _FakeSimulation:
  """Minimal stand-in for a Simulation, for exercising the edit endpoint."""

  def __init__(self):
    self.set_calls = []

  def set_component_dynamic_state(
      self, entity_name, component_name, key, value
  ):
    self.set_calls.append((entity_name, component_name, key, value))

  def make_checkpoint_data(self):
    return {'entities': {'alice': {}}, 'game_masters': {'gm': {}}}


def _request(url, method='GET', data=None, headers=None):
  body = json.dumps(data).encode('utf-8') if data is not None else None
  req = urllib.request.Request(url, data=body, method=method)
  if method == 'POST' and (
      not headers
      or not any(k.lower() == 'content-type' for k in headers)
  ):
    req.add_header('Content-Type', 'application/json')
  for key, value in (headers or {}).items():
    req.add_header(key, value)
  with urllib.request.urlopen(req, timeout=5) as response:
    return response.status, json.loads(response.read().decode('utf-8'))


class MergeLifecycleTest(parameterized.TestCase):
  """Exercise merged handlers and restart boundaries without opening sockets."""

  @parameterized.parameters('7', 'not-a-number')
  def test_rejected_edit_consumes_framed_body_before_reply(self, length):
    server = simulation_server.SimulationServer(port=0)
    handler_type = server._create_handler()
    handler = object.__new__(handler_type)
    handler.headers = {'Content-Length': length}
    handler.rfile = io.BytesIO(b'invalid')
    handler._send_json = mock.Mock()
    handler._handle_set_component_state()
    self.assertEqual(handler.rfile.tell(), 7 if length == '7' else 0)
    self.assertIn(
        'No simulation', handler._send_json.call_args.args[0]['message']
    )

  @parameterized.parameters(False, True)
  def test_old_handler_stays_stopped_and_unsubscribes_after_restart(
      self, scoped
  ):
    service = (
        operation_service.OperationService(project_id='test')
        if scoped
        else None
    )
    if service:
      service.set_view('developer', lambda: {})
    server = simulation_server.SimulationServer(
        port=0, operation_service=service
    )
    with mock.patch.object(
        simulation_server.http.server, 'ThreadingHTTPServer'
    ) as listener:
      server.start()
      handler_type = server._create_handler()
      server.stop()
      listener.return_value.server_close.assert_called_once()
      server.start()
      try:
        handler = object.__new__(handler_type)
        handler._request_audience = 'developer'
        handler.send_response = mock.Mock()
        handler.request_version = 'HTTP/1.1'
        # Use real send_header: Connection: keep-alive changes close_connection.
        handler.end_headers = mock.Mock()
        handler.wfile = io.BytesIO()
        if service:
          with mock.patch.object(
              service, 'unsubscribe', wraps=service.unsubscribe
          ) as unsubscribe:
            handler._serve_server_sent_events()
            unsubscribe.assert_called_once()
        else:
          handler._serve_server_sent_events()
          self.assertEmpty(server.server_sent_events_queues)
        self.assertEmpty(handler.wfile.getvalue())
        self.assertTrue(handler.close_connection)
      finally:
        server.stop()


class ListenerLifecycleTest(absltest.TestCase):
  """PR #379 lifecycle contracts adapted to both editor transports."""

  def test_same_port_restart_and_duplicate_start(self):
    server = simulation_server.SimulationServer(port=0)
    server.start()
    port = server.bound_port
    server.stop()
    replacement = simulation_server.SimulationServer(port=port)
    try:
      replacement.start()
      self.assertEqual(_request(f'http://127.0.0.1:{port}/status')[0], 200)
      with self.assertRaisesRegex(RuntimeError, 'already running'):
        replacement.start()
      self.assertEqual(_request(f'http://127.0.0.1:{port}/status')[0], 200)
    finally:
      replacement.stop()
      replacement.stop()

  def test_restart_closes_old_stream_and_cleans_subscription(self):
    server = simulation_server.SimulationServer(port=0)
    server.start()
    client = socket.create_connection(
        ('127.0.0.1', server.bound_port), timeout=3
    )
    try:
      client.sendall(b'GET /events HTTP/1.0\r\nHost: localhost\r\n\r\n')
      self.assertIn(b'200 OK', client.recv(4096))
      deadline = time.monotonic() + 3
      while (
          not server.server_sent_events_queues and time.monotonic() < deadline
      ):
        time.sleep(0.01)
      self.assertLen(server.server_sent_events_queues, 1)
      server.stop()
      server.start()
      while client.recv(4096):
        pass
      deadline = time.monotonic() + 3
      while server.server_sent_events_queues and time.monotonic() < deadline:
        time.sleep(0.01)
      self.assertEmpty(server.server_sent_events_queues)
      self.assertEqual(
          _request(f'http://127.0.0.1:{server.bound_port}/status')[0], 200
      )
    finally:
      client.close()
      server.stop()


class HostDefaultsTest(absltest.TestCase):

  def test_defaults_to_loopback_only(self):
    server = simulation_server.SimulationServer(port=0)
    self.assertEqual(server.host, '127.0.0.1')

  def test_host_is_configurable(self):
    server = simulation_server.SimulationServer(port=0, host='0.0.0.0')
    self.assertEqual(server.host, '0.0.0.0')

  def test_port_property_reflects_constructor_argument(self):
    server = simulation_server.SimulationServer(port=12345)
    self.assertEqual(server.port, 12345)

  def test_bound_port_raises_before_start(self):
    server = simulation_server.SimulationServer(port=0)
    with self.assertRaises(RuntimeError):
      _ = server.bound_port


class BroadcastTest(absltest.TestCase):

  def test_broadcast_step_delivers_to_all_queues(self):
    server = simulation_server.SimulationServer(port=0)
    q1: queue.Queue[str] = queue.Queue(maxsize=10)
    q2: queue.Queue[str] = queue.Queue(maxsize=10)
    server.server_sent_events_queues.extend([q1, q2])

    step_data = step_controller_lib.StepData(
        step=1,
        acting_entity='alice',
        action='wave',
        entity_actions={'alice': 'wave'},
        entity_logs={'alice': {}},
        game_master='gm',
    )
    server.broadcast_step(step_data)

    self.assertEqual(server.current_step_data['step'], 1)
    self.assertEqual(server.current_step_data['acting_entity'], 'alice')
    self.assertIn('data: ', q1.get_nowait())
    self.assertIn('data: ', q2.get_nowait())

  def test_broadcast_step_drops_full_queues(self):
    server = simulation_server.SimulationServer(port=0)
    full_queue: queue.Queue[str] = queue.Queue(maxsize=1)
    full_queue.put_nowait('already full')
    server.server_sent_events_queues.append(full_queue)

    step_data = step_controller_lib.StepData(
        step=1,
        acting_entity='alice',
        action='wave',
        entity_actions={},
        entity_logs={},
    )
    server.broadcast_step(step_data)

    # The full queue should have been dropped from the list rather than
    # raising or blocking.
    self.assertNotIn(full_queue, server.server_sent_events_queues)

  def test_broadcast_entity_info_caches_payload(self):
    server = simulation_server.SimulationServer(port=0)
    server.broadcast_entity_info(
        {'entities': {'alice': {}}, 'game_masters': {}}
    )
    self.assertIsNotNone(server.cached_entity_info)
    self.assertEqual(server.cached_entity_info['entities'], {'alice': {}})


class HttpEndpointsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.server = simulation_server.SimulationServer(
        port=0, html_content='<html>hi</html>'
    )
    self.server.start()
    self.base_url = f'http://127.0.0.1:{self.server.bound_port}'

  def tearDown(self):
    self.server.stop()
    super().tearDown()

  def test_serves_configured_host(self):
    self.assertEqual(self.server.host, '127.0.0.1')

  def test_serves_html_at_root(self):
    with urllib.request.urlopen(self.base_url + '/', timeout=5) as response:
      self.assertEqual(response.status, 200)
      self.assertEqual(response.read().decode('utf-8'), '<html>hi</html>')

  def test_status_endpoint_reports_paused_by_default(self):
    status, payload = _request(self.base_url + '/status')
    self.assertEqual(status, 200)
    self.assertTrue(payload['is_paused'])
    self.assertFalse(payload['is_running'])

  def test_post_play_resumes_and_get_status_reflects_it(self):
    self.server.set_simulation(_FakeSimulation())
    status, payload = _request(self.base_url + '/play', method='POST')
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'playing')
    self.assertTrue(self.server.step_controller.is_running)

  def test_post_pause(self):
    self.server.set_simulation(_FakeSimulation())
    self.server.step_controller.play()
    status, payload = _request(self.base_url + '/pause', method='POST')
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'paused')
    self.assertTrue(self.server.step_controller.is_paused)

  def test_post_cmd_endpoints_mirror_post_endpoints(self):
    self.server.set_simulation(_FakeSimulation())
    status, payload = _request(self.base_url + '/cmd/play', method='POST')
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'playing')
    self.assertEqual(payload['method'], 'POST')
    self.assertTrue(self.server.step_controller.is_running)

    status, payload = _request(self.base_url + '/cmd/pause', method='POST')
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'paused')
    self.assertEqual(payload['method'], 'POST')
    self.assertTrue(self.server.step_controller.is_paused)

  def test_unknown_path_returns_404(self):
    with self.assertRaises(urllib.error.HTTPError) as cm:
      urllib.request.urlopen(self.base_url + '/nonexistent', timeout=5)
    self.assertEqual(cm.exception.code, 404)

  def test_set_component_state_requires_paused(self):
    fake_sim = _FakeSimulation()
    self.server.set_simulation(fake_sim)
    self.server.step_controller.play()
    status, payload = _request(
        self.base_url + '/cmd/set_component_state',
        method='POST',
        data={
            'entity_name': 'alice',
            'component_name': 'memory',
            'key': 'foo',
            'value': 'bar',
        },
    )
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'error')
    self.assertIn('paused', payload['message'])
    self.assertEmpty(fake_sim.set_calls)
    self.assertIsNone(self.server.cached_entity_info)

  def test_rejected_malformed_body_preserves_state_error_and_recovers(self):
    fake_sim = _FakeSimulation()
    # Read both rejection responses fully, including when the body is too
    # malformed to decode. State guards still take precedence over parsing.
    for message in ('No simulation', 'paused'):
      with self.subTest(message=message):
        if message == 'paused':
          self.server.set_simulation(fake_sim)
          self.server.step_controller.play()
        req = urllib.request.Request(
            self.base_url + '/cmd/set_component_state',
            data=b'not JSON: ' + bytes([255]) * 65536,
            headers={'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
          self.assertEqual(response.status, 200)
          payload = json.loads(response.read().decode('utf-8'))
        self.assertEqual(payload['status'], 'error')
        self.assertIn(message, payload['message'])
        self.assertEmpty(fake_sim.set_calls)
        self.assertIsNone(self.server.cached_entity_info)

    self.server.step_controller.pause()
    status, payload = _request(
        self.base_url + '/cmd/set_component_state',
        method='POST',
        data={
            'entity_name': 'alice',
            'component_name': 'memory',
            'key': 'foo',
            'value': 'bar',
        },
    )
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'ok')
    self.assertEqual(fake_sim.set_calls, [('alice', 'memory', 'foo', 'bar')])

  def test_rejected_edit_reads_request_body_before_replying(self):
    # Replying without consuming the body can reset the client's connection
    # (observed intermittently for small bodies; reliable for large ones).
    status, payload = _request(
        self.base_url + '/cmd/set_component_state',
        method='POST',
        data={'entity_name': 'alice', 'value': 'x' * 4_000_000},
    )
    self.assertEqual(status, 200)
    self.assertIn('No simulation', payload['message'])

  def test_set_component_state_requires_simulation(self):
    self.assertTrue(self.server.step_controller.is_paused)
    status, payload = _request(
        self.base_url + '/cmd/set_component_state',
        method='POST',
        data={
            'entity_name': 'alice',
            'component_name': 'memory',
            'key': 'foo',
            'value': 'bar',
        },
    )
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'error')
    self.assertIn('No simulation', payload['message'])

  def test_set_component_state_success_updates_simulation_and_broadcasts(self):
    fake_sim = _FakeSimulation()
    self.server.set_simulation(fake_sim)
    self.assertTrue(self.server.step_controller.is_paused)

    status, payload = _request(
        self.base_url + '/cmd/set_component_state',
        method='POST',
        data={
            'entity_name': 'alice',
            'component_name': 'memory',
            'key': 'foo',
            'value': 'bar',
        },
    )
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'ok')
    self.assertEqual(fake_sim.set_calls, [('alice', 'memory', 'foo', 'bar')])
    self.assertIsNotNone(self.server.cached_entity_info)

  def test_set_component_state_missing_field_returns_error(self):
    self.server.set_simulation(_FakeSimulation())
    status, payload = _request(
        self.base_url + '/cmd/set_component_state',
        method='POST',
        data={'entity_name': 'alice'},  # missing component_name/key/value
    )
    self.assertEqual(status, 200)
    self.assertEqual(payload['status'], 'error')


class DirectOriginAndHeadersTest(parameterized.TestCase):
  """Tests CORS headers, Origin/Sec-Fetch-Site checks, and POST guards."""

  def setUp(self):
    super().setUp()
    self.fake_sim = _FakeSimulation()
    self.server = simulation_server.SimulationServer(
        port=0, html_content='<html>hi</html>'
    )
    self.server.set_simulation(self.fake_sim)
    self.server.start()
    self.addCleanup(self.server.stop)
    self.base_url = f'http://127.0.0.1:{self.server.bound_port}'
    self.same_origin = self.base_url

  def _open(self, path, method='GET', body=None, headers=None):
    req = urllib.request.Request(
        self.base_url + path,
        data=body,
        method=method,
        headers=headers or {},
    )
    return urllib.request.urlopen(req, timeout=5)

  def test_json_and_sse_responses_omit_wildcard_cors(self):
    with self._open('/status') as response:
      self.assertEqual(response.status, 200)
      self.assertIsNone(response.headers.get('Access-Control-Allow-Origin'))

    with self._open(
        '/play',
        method='POST',
        body=b'{}',
        headers={'Content-Type': 'application/json'},
    ) as response:
      self.assertEqual(response.status, 200)
      self.assertIsNone(response.headers.get('Access-Control-Allow-Origin'))

    client = socket.create_connection(
        ('127.0.0.1', self.server.bound_port), timeout=3
    )
    try:
      client.sendall(
          f'GET /events HTTP/1.0\r\nHost: 127.0.0.1:{self.server.bound_port}'
          '\r\n\r\n'.encode('ascii')
      )
      header_bytes = b''
      while b'\r\n\r\n' not in header_bytes:
        chunk = client.recv(4096)
        if not chunk:
          break
        header_bytes += chunk
      headers_text = header_bytes.split(b'\r\n\r\n', 1)[0].decode('latin-1')
      self.assertIn('200 OK', headers_text)
      self.assertNotIn('Access-Control-Allow-Origin', headers_text)
    finally:
      client.close()

  @parameterized.parameters('/cmd/play', '/cmd/pause', '/cmd/step')
  def test_get_cmd_endpoints_return_405_without_mutating_state(self, path):
    self.assertTrue(self.server.step_controller.is_paused)
    with self.assertRaises(urllib.error.HTTPError) as cm:
      self._open(path, method='GET')
    self.assertEqual(cm.exception.code, 405)
    self.assertEqual(cm.exception.headers.get('Allow'), 'POST')
    self.assertIsNone(cm.exception.headers.get('Access-Control-Allow-Origin'))
    self.assertTrue(self.server.step_controller.is_paused)

  @parameterized.product(
      path=('/events', '/status', '/project'),
      headers=(
          {'Origin': 'https://other.example'},
          {'Origin': 'null'},
          {'Origin': 'http://localhost:8080'},
          {'Sec-Fetch-Site': 'cross-site'},
          {'Sec-Fetch-Site': 'same-site'},
      ),
  )
  def test_cross_origin_get_endpoints_rejected(self, path, headers):
    with self.assertRaises(urllib.error.HTTPError) as cm:
      self._open(path, method='GET', headers=headers)
    self.assertEqual(cm.exception.code, 403)
    self.assertIsNone(cm.exception.headers.get('Access-Control-Allow-Origin'))
    self.assertEmpty(self.server.server_sent_events_queues)

  @parameterized.parameters('same-origin', 'none')
  def test_same_origin_and_direct_navigation_get_status_allowed(
      self, fetch_site
  ):
    with self._open(
        '/status', headers={'Sec-Fetch-Site': fetch_site}
    ) as response:
      self.assertEqual(response.status, 200)
      self.assertIsNone(response.headers.get('Access-Control-Allow-Origin'))

  def test_same_origin_get_with_origin_header_allowed(self):
    with self._open(
        '/status',
        headers={
            'Origin': self.same_origin,
            'Sec-Fetch-Site': 'same-origin',
        },
    ) as response:
      self.assertEqual(response.status, 200)

  @parameterized.product(
      path=(
          '/play',
          '/pause',
          '/step',
          '/stop',
          '/cmd/play',
          '/cmd/pause',
          '/cmd/step',
          '/cmd/set_component_state',
          '/project',
          '/project/run',
      ),
      bad_headers=(
          {'Origin': 'https://other.example', 'Content-Type': 'text/plain'},
          {
              'Origin': 'https://other.example',
              'Content-Type': 'application/json',
          },
          {'Origin': 'null', 'Content-Type': 'application/json'},
          {'Sec-Fetch-Site': 'cross-site', 'Content-Type': 'application/json'},
          {'Sec-Fetch-Site': 'same-site', 'Content-Type': 'application/json'},
      ),
  )
  def test_cross_origin_post_endpoints_rejected(self, path, bad_headers):
    payload = json.dumps({
        'entity_name': 'alice',
        'component_name': 'memory',
        'key': 'context',
        'value': 'updated_value',
    }).encode('utf-8')
    with self.assertRaises(urllib.error.HTTPError) as cm:
      self._open(path, method='POST', body=payload, headers=bad_headers)
    self.assertEqual(cm.exception.code, 403)
    self.assertIsNone(cm.exception.headers.get('Access-Control-Allow-Origin'))
    self.assertTrue(self.server.step_controller.is_paused)
    self.assertEmpty(self.fake_sim.set_calls)

  @parameterized.product(
      path=(
          '/play',
          '/cmd/play',
          '/cmd/set_component_state',
          '/project',
          '/project/run',
      ),
      headers=(
          {'Content-Type': 'text/plain'},
          {'Content-Type': 'application/x-www-form-urlencoded'},
          {},
      ),
  )
  def test_post_requires_json_content_type(self, path, headers):
    payload = json.dumps({
        'entity_name': 'alice',
        'component_name': 'memory',
        'key': 'context',
        'value': 'updated_value',
    }).encode('utf-8')
    with self.assertRaises(urllib.error.HTTPError) as cm:
      self._open(path, method='POST', body=payload, headers=headers)
    self.assertEqual(cm.exception.code, 415)
    self.assertIsNone(cm.exception.headers.get('Access-Control-Allow-Origin'))
    self.assertTrue(self.server.step_controller.is_paused)
    self.assertEmpty(self.fake_sim.set_calls)

  def test_same_origin_post_with_json_charset_succeeds(self):
    payload = json.dumps({
        'entity_name': 'alice',
        'component_name': 'memory',
        'key': 'context',
        'value': 'updated',
    }).encode('utf-8')
    with self._open(
        '/cmd/set_component_state',
        method='POST',
        body=payload,
        headers={
            'Origin': self.same_origin,
            'Sec-Fetch-Site': 'same-origin',
            'Content-Type': 'application/json; charset=utf-8',
        },
    ) as response:
      self.assertEqual(response.status, 200)
      self.assertIsNone(response.headers.get('Access-Control-Allow-Origin'))
      result = json.loads(response.read().decode('utf-8'))
    self.assertEqual(result['status'], 'ok')
    self.assertEqual(
        self.fake_sim.set_calls, [('alice', 'memory', 'context', 'updated')]
    )

  def test_same_origin_post_cmd_endpoints_succeed(self):
    headers = {
        'Origin': self.same_origin,
        'Sec-Fetch-Site': 'same-origin',
        'Content-Type': 'application/json',
    }
    with self._open(
        '/cmd/play', method='POST', body=b'{}', headers=headers
    ) as response:
      self.assertEqual(response.status, 200)
      self.assertIsNone(response.headers.get('Access-Control-Allow-Origin'))
      self.assertEqual(
          json.loads(response.read().decode('utf-8'))['status'], 'playing'
      )
    self.assertTrue(self.server.step_controller.is_running)

    with self._open(
        '/cmd/pause', method='POST', body=b'{}', headers=headers
    ) as response:
      self.assertEqual(response.status, 200)
      self.assertEqual(
          json.loads(response.read().decode('utf-8'))['status'], 'paused'
      )
    self.assertTrue(self.server.step_controller.is_paused)

    with self._open(
        '/cmd/step', method='POST', body=b'{}', headers=headers
    ) as response:
      self.assertEqual(response.status, 200)
      self.assertEqual(
          json.loads(response.read().decode('utf-8'))['status'], 'stepping'
      )

  def test_operation_service_cross_origin_get_rejected(self):
    service = operation_service.OperationService(project_id='test')
    service.set_view('developer', lambda: {'secret': 'value'})
    op_server = simulation_server.SimulationServer(
        port=0, operation_service=service
    )
    op_server.start()
    self.addCleanup(op_server.stop)
    for path in ('/api/events', '/api/state', '/api/operations'):
      req = urllib.request.Request(
          f'http://127.0.0.1:{op_server.bound_port}{path}',
          headers={'Origin': 'https://other.example'},
      )
      with self.assertRaises(urllib.error.HTTPError) as cm:
        urllib.request.urlopen(req, timeout=5)
      self.assertEqual(cm.exception.code, 403)
      self.assertIsNone(cm.exception.headers.get('Access-Control-Allow-Origin'))


if __name__ == '__main__':
  absltest.main()
