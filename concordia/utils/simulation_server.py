# Copyright 2024 DeepMind Technologies Limited.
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

"""HTTP server for real-time simulation visualization.

This module provides a server that serves the visualization UI and broadcasts
simulation updates via Server-Sent Events (SSE).
"""

from collections.abc import Callable
import copy
import http.server
import json
import queue
import sys
import threading
from typing import Any
import urllib.parse

from concordia.environment import step_controller as step_controller_lib
from concordia.typing import prefab as prefab_lib
from concordia.utils import browser_sessions as browser_sessions_lib
from concordia.utils import operation_service as operation_service_lib
from concordia.utils import project_config
from concordia.utils import project_operations
from concordia.utils import visual_interface


class SimulationServer:
  """HTTP server for real-time simulation control and visualization.

  Features:
    - Serves static HTML visualization
    - Server-Sent Events endpoint for real-time step updates
    - POST endpoints for play/pause/step control
  """

  def __init__(
      self,
      port: int = 8080,
      html_content: str = '',
      host: str = '127.0.0.1',
      operation_service: operation_service_lib.OperationService | None = None,
      audience: str = 'developer',
      browser_sessions: browser_sessions_lib.BrowserSessions | None = None,
      public_origin: str | None = None,
  ):
    """Initialize the simulation server.

    Args:
      port: Port to serve on.
      html_content: Static HTML content to serve at the root.
      host: Interface to bind to. Defaults to the loopback interface only, since
        this server has no authentication and its endpoints (including
        `/cmd/set_component_state`, which can overwrite arbitrary simulation
        state) are unauthenticated. Pass '0.0.0.0' explicitly to accept
        connections from other machines on the network.
      operation_service: Optional shared operation registry. When set, only the
        capability-bound API is exposed; direct runtime endpoints are disabled.
      audience: Fixed audience for this listener, never supplied by a request.
      browser_sessions: Optional host-approved cookies instead of a fixed
        audience. Only the trusted developer listener may approve roles.
      public_origin: Exact HTTPS proxy origin browsers must use for mutations.
        Omit for direct HTTP access using the request's Host header. Forwarded
        headers are not trusted to choose it. An integrated developer editor
        must only be proxied behind private, restricted access.
    """
    if (
        browser_sessions is not None
        and not browser_sessions.secure
        and host not in ('127.0.0.1', '::1', 'localhost')
    ):
      raise ValueError(
          'Remote browser sessions require Secure cookies and HTTPS.'
      )
    if (
        browser_sessions is not None
        and browser_sessions.secure
        and public_origin is None
    ):
      raise ValueError(
          'Secure browser sessions require an exact HTTPS public_origin.'
      )
    if browser_sessions is not None and operation_service is None:
      raise ValueError('Browser sessions require a capability-bound service.')
    if public_origin is not None:
      origin = urllib.parse.urlsplit(public_origin)
      if (
          origin.scheme != 'https'
          or not origin.netloc
          or origin.path
          or origin.query
          or origin.fragment
          or origin.username
      ):
        raise ValueError(
            'public_origin must be an exact HTTPS origin without a path.'
        )
    self._browser_sessions = browser_sessions
    self._public_origin = public_origin
    self._operation_service = operation_service
    self._audience = audience
    self._project_editor: project_operations.ProjectEditor | None = None
    self._stopping = threading.Event()
    self._project_lock = threading.RLock()
    self._project_registry: project_config.Registry | None = None
    self._project_document: dict[str, Any] | None = None
    self._project_revision = 0
    self._project_run: dict[str, Any] = {'status': 'not_started'}
    self._project_runner: Callable[[prefab_lib.Config], None] | None = None
    self._project_runner_with_steps: (
        Callable[[prefab_lib.Config, int], None] | None
    ) = None
    self._project_thread: threading.Thread | None = None
    self._runtime_html = ''
    self._project_title = 'Initial project'
    self._port = port
    self._html_content = html_content
    self._host = host
    self._step_controller = step_controller_lib.StepController(
        start_paused=True
    )
    self._server_sent_events_queues: list[queue.Queue[str]] = []
    self._server_sent_events_lock = threading.Lock()
    self._current_step_data: dict[str, Any] = {}
    self._cached_entity_info: dict[str, Any] | None = None
    self._simulation: Any = None
    self._completed = False
    self._completion_reason = ''
    self._status_revision = 0
    self._server: http.server.ThreadingHTTPServer | None = None
    self._server_thread: threading.Thread | None = None
    print(f'[SERVER INIT] SimulationServer initialized on port {port}')
    sys.stdout.flush()

  @property
  def operation_service(self) -> operation_service_lib.OperationService | None:
    """The configured capability service, also usable by in-process clients."""
    return self._operation_service

  @property
  def is_serving(self) -> bool:
    """Whether this listener is serving requests."""
    return self._server is not None

  @property
  def host(self) -> str:
    """Get the interface the server binds to."""
    return self._host

  @property
  def port(self) -> int:
    """Get the port the server was configured to listen on.

    If the server was started with `port=0`, use `bound_port` instead to get
    the OS-assigned port actually in use.
    """
    return self._port

  @property
  def bound_port(self) -> int:
    """Get the port the running server is actually bound to.

    Raises:
      RuntimeError: If the server has not been started.
    """
    if self._server is None:
      raise RuntimeError('Server has not been started.')
    return self._server.server_address[1]

  @property
  def step_controller(self) -> step_controller_lib.StepController:
    """Get the step controller for use by the simulation."""
    return self._step_controller

  @property
  def html_content(self) -> str:
    """Get the HTML content to serve."""
    return self._html_content

  @property
  def current_step_data(self) -> dict[str, Any]:
    """Get the current step data."""
    return self._current_step_data

  @property
  def server_sent_events_lock(self) -> threading.Lock:
    """Get the lock for thread-safe Server-Sent Events queue access."""
    return self._server_sent_events_lock

  @property
  def server_sent_events_queues(self) -> list[queue.Queue[str]]:
    """Get the list of Server-Sent Events client queues."""
    return self._server_sent_events_queues

  @property
  def cached_entity_info(self) -> dict[str, Any] | None:
    """Get cached entity info for new SSE clients."""
    return self._cached_entity_info

  def set_html_content(self, html_content: str) -> None:
    """Update the HTML content to serve."""
    self._html_content = html_content

  def set_simulation(self, simulation: Any) -> None:
    """Bind the simulation instance for run controls and dynamic state editing.

    This must be called after the Simulation object is created so that
    the server can forward edit requests to it.

    Args:
      simulation: The Simulation instance.
    """
    if self._project_editor is not None:
      document = (
          self._project_editor.runtime_document
          or self.get_project()['document']
      )
      project_config.Registry.apply_dynamic_states(document, simulation)
    with self._server_sent_events_lock:
      self._simulation = simulation
      self._status_revision += 1
      self._broadcast_locked(self._status_event_locked())

  @property
  def simulation(self) -> Any:
    """Get the simulation instance."""
    return self._simulation

  def _status_locked(self) -> dict[str, Any]:
    """Build a status snapshot while holding the SSE lock."""
    running = self._step_controller.is_running
    if self._completed:
      state = 'completed'
    elif self._step_controller.should_stop():
      state = 'stopped'
    elif self._simulation is None:
      state = 'empty'
    else:
      state = 'running' if running else 'paused'
    return {
        'state': state,
        'is_running': state == 'running',
        'is_paused': not running,
        'is_completed': self._completed,
        'completion_reason': self._completion_reason,
        'current_step': self._current_step_data.get('step', 0),
        'revision': self._status_revision,
    }

  def get_status(self) -> dict[str, Any]:
    """Return authoritative controls, completion and last observed step.

    Bind a simulation with set_simulation() before accepting run commands.
    A step command requests permission; only broadcast_step() updates the
    observed counter. Call broadcast_completion() when the run finishes.
    """
    with self._server_sent_events_lock:
      return self._status_locked()

  def _status_event_locked(self) -> dict[str, Any]:
    event: dict[str, Any] = {'control_status': self._status_locked()}
    if self._completed:
      event.update(completion=True, message=self._completion_reason)
    return event

  def _broadcast_locked(self, data: dict[str, Any]) -> None:
    message = f'data: {json.dumps(data)}\n\n'
    for client in list(self._server_sent_events_queues):
      try:
        client.put_nowait(message)
      except queue.Full:
        self._server_sent_events_queues.remove(client)

  def execute_command(self, command: str) -> dict[str, Any]:
    """Apply a run-control command and publish its authoritative result."""
    actions = {
        'play': (self._step_controller.play, 'playing'),
        'pause': (self._step_controller.pause, 'paused'),
        'step': (self._step_controller.step, 'stepping'),
        'stop': (self._step_controller.stop, 'stopped'),
    }
    if command not in actions:
      raise ValueError(f'Unknown command: {command}')
    with self._server_sent_events_lock:
      status = self._status_locked()
      if status['state'] in ('empty', 'completed', 'stopped'):
        return {
            'status': 'error',
            'message': f"Cannot {command}: simulation is {status['state']}.",
            'control_status': status,
        }
      if command == 'step' and status['is_running']:
        return {
            'status': 'error',
            'message': 'Pause before requesting a single step.',
            'control_status': status,
        }
      action, result = actions[command]
      action()
      self._status_revision += 1
      event = self._status_event_locked()
      self._broadcast_locked(event)
      return {'status': result, **event}

  def broadcast_step(self, step_data: step_controller_lib.StepData) -> None:
    """Broadcast step data to all connected Server-Sent Events clients.

    Args:
      step_data: The step data to broadcast.
    """
    current_step_data = {
        'step': step_data.step,
        'acting_entity': step_data.acting_entity,
        'action': step_data.action,
        'entity_actions': step_data.entity_actions,
        'entity_logs': step_data.entity_logs,
        'game_master': step_data.game_master,
    }
    with self._server_sent_events_lock:
      self._current_step_data = current_step_data
      self._status_revision += 1
      self._broadcast_locked({
          **current_step_data,
          'control_status': self._status_locked(),
      })

    if self._project_editor:
      self._project_editor.record_step(current_step_data)

  def broadcast_completion(self, reason: str = 'Runner completed.') -> None:
    """Retain completion for status/reconnect and notify connected clients."""
    with self._server_sent_events_lock:
      self._completed = True
      self._completion_reason = reason
      self._step_controller.pause()
      self._status_revision += 1
      self._broadcast_locked(self._status_event_locked())

  def broadcast_entity_info(self, checkpoint_data: dict[str, Any]) -> None:
    """Broadcast entity component info to all connected SSE clients.

    This sends the initial checkpoint data (containing component metadata)
    so the inspector panel can display component information in serve mode.

    Args:
      checkpoint_data: The checkpoint data from sim.make_checkpoint_data().
    """
    entity_info = {
        'entity_info': True,
        'entities': checkpoint_data.get('entities', {}),
        'game_masters': checkpoint_data.get('game_masters', {}),
    }
    self._cached_entity_info = entity_info
    message = f'data: {json.dumps(entity_info)}\n\n'
    with self._server_sent_events_lock:
      for q in self._server_sent_events_queues:
        try:
          q.put_nowait(message)
        except queue.Full:
          pass

    if self._project_editor:
      self._project_editor.receive_checkpoint(checkpoint_data)

  def subscribe_to_events(self) -> queue.Queue[str]:
    """Subscribe with an atomic retained snapshot, including completion."""
    client: queue.Queue[str] = queue.Queue(maxsize=100)
    with self._server_sent_events_lock:
      self._server_sent_events_queues.append(client)
      initial_events = []
      if self._current_step_data:
        initial_events.append(self._current_step_data)
      if self._cached_entity_info:
        initial_events.append(self._cached_entity_info)
      initial_events.append(self._status_event_locked())
      for event in initial_events:
        client.put_nowait(f'data: {json.dumps(event)}\n\n')
    return client

  def set_project_log(self, log) -> None:
    """Retain the runner's standard SimulationLog for session log analysis."""
    with self._project_lock:
      if self._project_editor is not None:
        self._project_editor.structured_log = log

  def configure_project(
      self,
      registry: project_config.Registry,
      document: dict[str, Any],
      run: Callable[[prefab_lib.Config], None] | None = None,
      *,
      integrated: bool = False,
      run_with_steps: Callable[[prefab_lib.Config, int], None] | None = None,
      title: str = 'Initial project',
      preview: Callable[[prefab_lib.Config], Any] | None = None,
      viewers: dict[str, Callable[[], str] | str] | None = None,
  ) -> None:
    """Enable initial-project authoring with a trusted, caller-owned runner.

    Supply exactly one runner. The run callback receives a fresh Config.
    run_with_steps receives that unchanged Config and a requested step count,
    validated against Config.default_max_steps. Pass the count to the standard
    Simulation.play(max_steps=...) method. This enables the editor's per-run
    length control, initially min(10, Config.default_max_steps).
    Both callbacks are invoked only by explicit Run.
    It should bind the new standard Simulation to this server, provide its
    runtime visualization, and call Simulation.play with the existing controller
    and broadcast callbacks. Saving a draft never changes the bound simulation.
    integrated enables the OperationService-backed phone editor; preview is an
    optional trusted build-only callback returning a fresh Simulation (enabling
    initial dynamic field overrides) or make_checkpoint_data() for inspection,
    with
    no model calls or simulation execution. viewers maps labels to trusted HTML
    providers or HTTP(S) URLs for an isolated central iframe. Configure before
    starting the server.
    Args:
      registry: Project template registry.
      document: Initial project configuration document.
      run: Optional runner callback accepting a Config.
      integrated: Whether to enable the OperationService-backed editor.
      run_with_steps: Optional runner callback accepting a Config and step
        count.
      title: Title for the project editor.
      preview: Optional build-only callback for component inspection.
      viewers: Optional mapping of viewer labels to HTML providers or URLs.

    Raises:
      ValueError: If runner or integrated editor configuration is invalid.
      RuntimeError: If project authoring or simulation is already configured.
    """
    if (run is None) == (run_with_steps is None):
      raise ValueError('Supply exactly one of run or run_with_steps.')
    if integrated and (self.is_serving or self._operation_service is not None):
      raise ValueError(
          'Configure the integrated editor before starting a fresh listener.'
      )
    normalized = registry.normalize(document)
    with self._project_lock:
      if self._project_registry is not None:
        raise RuntimeError('Project authoring is already configured.')
      if self._simulation is not None:
        raise RuntimeError(
            'Configure the initial project before binding runtime state.'
        )
      self._project_registry = registry
      self._project_document = normalized
      self._project_runner = run
      self._project_runner_with_steps = run_with_steps
      self._project_title = title
      if integrated:
        editor = project_operations.ProjectEditor(
            self, registry, preview, viewers=viewers
        )
        editor.definition_view = editor.prepare(normalized)
        self._project_editor = editor
        self._operation_service = editor.service
        self._project_lock = editor.service.lock
      self.set_html_content(
          visual_interface.visualize_config_to_html(
              registry.to_config(normalized),
              project_mode=True,
              title=self._project_title,
              integrated=integrated,
          )
      )

  def get_project(self) -> dict[str, Any]:
    """Get an owned initial draft and its separate run status."""
    with self._project_lock:
      if self._project_document is None:
        raise ValueError('Initial-project authoring is not configured.')
      run_limits = None
      if self._project_runner_with_steps is not None:
        run_limits = {
            'maximum_steps': self._project_document['max_steps'],
            'default_requested_steps': min(
                10, self._project_document['max_steps']
            ),
        }
      return copy.deepcopy({
          'document': self._project_document,
          'revision': self._project_revision,
          'run': self._project_run,
          'run_limits': run_limits,
      })

  def replace_project(self, text: str, revision: int) -> dict[str, Any]:
    """Atomically replace a valid draft; reject stale or active-run edits."""
    with self._project_lock:
      if self._project_registry is None:
        raise ValueError('Initial-project authoring is not configured.')
      self._check_project_revision(revision)
      normalized = self._project_registry.loads(text)
      prepared = (
          self._project_editor.prepare(normalized)
          if self._project_editor
          else None
      )
      html = visual_interface.visualize_config_to_html(
          self._project_registry.to_config(normalized),
          title=self._project_title,
          project_mode=True,
          integrated=self._project_editor is not None,
      )
      if self._project_editor:
        self._project_editor.definition_view = prepared
      self._project_document = normalized
      self.set_html_content(html)
      self._project_revision += 1
      return self.get_project()

  def _check_project_revision(self, revision: int) -> None:
    """Validate that no run is active and the revision matches the draft."""
    if self._project_run['status'] == 'active' or (
        self._project_thread is not None and self._project_thread.is_alive()
    ):
      raise ValueError(
          'A run is active (including paused). Finish it before replacing or'
          ' running a project.'
      )
    if (
        not isinstance(revision, int)
        or isinstance(revision, bool)
        or revision != self._project_revision
    ):
      raise ValueError(
          'The draft changed in another tab. Reopen the current draft before'
          ' saving.'
      )

  def run_project(
      self, revision: int, requested_steps: int | None = None
  ) -> dict[str, Any]:
    """Start the saved revision, rejecting concurrent runs."""
    with self._project_lock:
      if self._project_registry is None or (
          self._project_runner is None
          and self._project_runner_with_steps is None
      ):
        raise ValueError('Initial-project authoring is not configured.')
      self._check_project_revision(revision)
      config = self._project_registry.to_config(self._project_document)
      if self._project_runner_with_steps is not None:
        if requested_steps is None:
          requested_steps = min(10, config.default_max_steps)
        if (
            not isinstance(requested_steps, int)
            or isinstance(requested_steps, bool)
            or not 1 <= requested_steps <= config.default_max_steps
        ):
          raise ValueError(
              'Requested steps must be an integer from 1 to'
              f' {config.default_max_steps}.'
          )
      elif requested_steps is not None:
        raise ValueError('This runner does not support requested steps.')
      self._project_run = {'status': 'active', 'revision': revision}
      if requested_steps is not None:
        self._project_run.update(
            requested_steps=requested_steps,
            maximum_steps=config.default_max_steps,
        )
      with self._server_sent_events_lock:
        # The saved draft starts a new run, not a continuation of the old one.
        # Do not expose its terminal flag, retained state or controls while the
        # trusted runner is constructing and binding the next Simulation.
        self._step_controller = step_controller_lib.StepController(
            start_paused=False
        )
        self._simulation = None
        self._completed = False
        self._completion_reason = ''
        self._current_step_data = {}
        self._cached_entity_info = None
        self._status_revision += 1
        self._broadcast_locked(self._status_event_locked())
      self._runtime_html = ''
      if self._project_editor:
        self._project_editor.begin(config)
      self._project_thread = threading.Thread(
          target=self._run_project, args=(config, requested_steps), daemon=True
      )
      self._project_thread.start()
      return self.get_project()

  def _run_project(
      self, config: prefab_lib.Config, requested_steps: int | None = None
  ) -> None:
    """Execute the configured project runner in a background thread."""
    outcome = {'status': 'completed'}
    try:
      if self._project_runner_with_steps is not None:
        assert requested_steps is not None
        self._project_runner_with_steps(config, requested_steps)
      else:
        assert self._project_runner is not None
        self._project_runner(config)
    except Exception as error:  # pylint: disable=broad-exception-caught
      # Retain a failed draft for correction/export, not a lost thread.
      outcome = {'status': 'failed', 'message': str(error)}
    finally:
      with self._project_lock:
        # Publish completion only after this run's controller is finalized.
        self._step_controller.pause()
        if outcome['status'] == 'completed':
          outcome['message'] = (
              self.get_status()['completion_reason'] or 'Runner completed.'
          )
        self._project_run.update(outcome)
        if self._project_editor:
          self._project_editor.finished()

  @property
  def runtime_html_content(self) -> str:
    """Get the bound runtime visualization, separate from the initial draft."""
    return self._runtime_html

  def set_runtime_html_content(self, html_content: str) -> None:
    """Set the existing runtime inspector, separate from the initial draft."""
    self._runtime_html = html_content

  def _create_handler(self):
    """Create a request handler class with access to server state."""
    server = self
    operation_service = self._operation_service
    stopping = self._stopping
    audience = self._audience
    browser_sessions = self._browser_sessions
    public_origin = self._public_origin

    class Handler(http.server.BaseHTTPRequestHandler):
      """HTTP request handler for simulation server."""

      def log_message(self, format: str, *args: Any) -> None:  # pylint: disable=redefined-builtin
        """Suppress HTTP request logging."""
        del format, args  # Unused

      def handle(self):
        try:
          super().handle()
        except (ConnectionResetError, BrokenPipeError):
          # Normal browser disconnect, including an abandoned SSE connection.
          # An accepted mutation remains protected by the service retry ledger.
          pass

      def end_headers(self):
        if getattr(self, '_session_cookie', None):
          self.send_header('Set-Cookie', self._session_cookie)
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

      def _identify(self):
        """Resolve the request audience from the session cookie if configured."""
        self._request_audience = audience
        if browser_sessions is not None:
          try:
            self._request_audience, self._session_cookie = (
                browser_sessions.identify(
                    self.headers.get('Cookie'),
                    create=self.command == 'GET' and self.path == '/',
                )
            )
          except operation_service_lib.OperationError as error:
            self._send_json(
                {'error': {'code': error.code, 'message': str(error)}}, 403
            )
            return False
        return True

      def _expected_origin(self) -> str:
        """Return the exact browser origin allowed for this request."""
        return public_origin or 'http://' + (self.headers.get('Host') or '')

      def _check_origin(self, *, allow_none_fetch_site: bool = False) -> bool:
        """Reject cross-origin browser requests.

        Non-browser requests without Origin or Sec-Fetch-Site headers are
        allowed; browser requests with a mismatched Origin or non-same-origin
        Sec-Fetch-Site header are rejected with 403.

        Args:
          allow_none_fetch_site: Whether to permit `Sec-Fetch-Site: none`
            (direct address-bar navigation to read-only endpoints).

        Returns:
          True if the request may proceed, False if a 403 error was sent.
        """
        origin = self.headers.get('Origin')
        expected_origin = self._expected_origin()
        sec_fetch_site = self.headers.get('Sec-Fetch-Site')
        allowed_sites = (
            ('same-origin', 'none')
            if allow_none_fetch_site
            else ('same-origin',)
        )
        if (origin is not None and origin != expected_origin) or (
            sec_fetch_site is not None and sec_fetch_site not in allowed_sites
        ):
          self.close_connection = True
          if operation_service is not None:
            message = 'Same-origin requests only.'
            if public_origin is not None:
              message += f' Open the editor at {public_origin}/'
            self._send_json(
                {'error': {'code': 'origin', 'message': message}}, 403
            )
          else:
            self._send_json(
                {
                    'status': 'error',
                    'error': 'Cross-origin request denied.',
                    'message': 'Cross-origin request denied.',
                },
                403,
            )
          return False
        return True

      def _check_json_content_type(self) -> bool:
        """Require Content-Type: application/json to mandate CORS preflight."""
        content_type = self.headers.get('Content-Type') or ''
        media_type = content_type.split(';', 1)[0].strip().lower()
        if media_type != 'application/json':
          self.close_connection = True
          self._send_json(
              {
                  'status': 'error',
                  'error': 'Content-Type must be application/json.',
                  'message': 'Content-Type must be application/json.',
              },
              415,
          )
          return False
        return True

      def _drain_body(self, max_bytes: int = 1024 * 1024) -> None:
        """Consume a small framed request body before replying."""
        try:
          length = int(self.headers.get('Content-Length', 0))
        except ValueError:
          return
        if 0 < length <= max_bytes:
          self.rfile.read(length)

      def do_GET(self) -> None:  # pylint: disable=invalid-name
        """Handle HTML, events, status and command requests."""
        print(f'[SERVER] GET request received: {self.path}')

        sys.stdout.flush()
        if operation_service is not None:
          if not self._identify():
            return
          self._handle_operation_get()
          return
        if self.path == '/project':
          if not self._check_origin(allow_none_fetch_site=True):
            return
          try:
            self._send_json(server.get_project())
          except ValueError as error:
            self._send_json({'error': str(error)}, 400)
        elif self.path == '/runtime':
          if server.runtime_html_content:
            self._serve_html(server.runtime_html_content)
          else:
            self.send_error(404, 'Run the initial project first.')
        elif self.path == '/':
          self._serve_html()
        elif self.path == '/events':
          if not self._check_origin(allow_none_fetch_site=True):
            return
          self._serve_server_sent_events()
        elif self.path == '/status':
          if not self._check_origin(allow_none_fetch_site=True):
            return
          self._serve_status()
        elif self.path in ('/cmd/step', '/cmd/play', '/cmd/pause'):
          self._send_json(
              {
                  'status': 'error',
                  'error': 'Method not allowed; use POST.',
                  'message': 'Method not allowed; use POST.',
              },
              405,
              extra_headers={'Allow': 'POST'},
          )
        else:
          self.send_error(404)

      def do_POST(self) -> None:  # pylint: disable=invalid-name
        """Handle POST requests for simulation control commands."""
        if operation_service is not None:
          self.close_connection = True
          try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 1024 * 1024:
              raise ValueError('Invalid body size')
            self.connection.settimeout(10)
            self._operation_body = self.rfile.read(length)
          except (ValueError, TimeoutError, OSError):
            self._send_json(
                {
                    'error': {
                        'code': 'invalid_request',
                        'message': 'Body must be 1 byte to 1 MiB.',
                    }
                },
                400,
            )
            return
          if not self._identify():
            return
          self._handle_operation_post()
          return
        if not self._check_origin():
          return
        if self.path not in (
            '/project',
            '/project/run',
            '/play',
            '/pause',
            '/step',
            '/stop',
            '/cmd/play',
            '/cmd/pause',
            '/cmd/step',
            '/cmd/set_component_state',
        ):
          print(f'[SERVER] Unknown path: {self.path}')
          self.send_error(404)
          return
        if not self._check_json_content_type():
          return
        if self.path in ('/project', '/project/run'):
          self._handle_project()
        elif self.path in ('/play', '/pause', '/step', '/stop'):
          self._drain_body()
          self._send_json(server.execute_command(self.path[1:]))
        elif self.path in ('/cmd/play', '/cmd/pause', '/cmd/step'):
          self._drain_body()
          result = server.execute_command(self.path.rsplit('/', 1)[1])
          self._send_json({**result, 'method': 'POST'})
        elif self.path == '/cmd/set_component_state':
          self._handle_set_component_state()

      def _handle_operation_get(self) -> None:
        """Handle GET requests on capability-bound operation routes."""
        # Dedicated capability-bound listeners NEVER fall through to direct
        # runtime checkpoint, status or mutation routes, including developer
        # listeners.
        service = operation_service
        assert service is not None
        if self.path == '/':
          self._serve_html()
        elif self.path == '/api/session' and browser_sessions is not None:
          if not self._check_origin(allow_none_fetch_site=True):
            return
          self._send_json(browser_sessions.own(self._request_audience))
        elif self.path == '/api/operations':
          if not self._check_origin(allow_none_fetch_site=True):
            return
          self._send_json(service.discover(self._request_audience))
        elif self.path == '/api/state':
          if not self._check_origin(allow_none_fetch_site=True):
            return
          self._send_json(service.snapshot(self._request_audience))
        elif self.path == '/api/events':
          if not self._check_origin(allow_none_fetch_site=True):
            return
          self._serve_server_sent_events()
        else:
          self._send_json(
              {
                  'error': {
                      'code': 'not_found',
                      'message': 'Use /api/operations.',
                  }
              },
              404,
          )

      def _handle_operation_post(self) -> None:
        """Handle POST requests on capability-bound operation routes."""
        service = operation_service
        assert service is not None
        # Consume or close rejected bodies; never leave unread bytes on reuse.
        self.close_connection = True
        joining = self.path == '/api/join' and browser_sessions is not None
        if self.path != '/api/dispatch' and not joining:
          self._send_json(
              {
                  'error': {
                      'code': 'not_found',
                      'message': 'Use /api/operations.',
                  }
              },
              404,
          )
          return
        origin = self.headers.get('Origin')
        expected_origin = self._expected_origin()
        sec_fetch_site = self.headers.get('Sec-Fetch-Site')
        if (
            (origin is not None and origin != expected_origin)
            or (browser_sessions is not None and origin != expected_origin)
            or (sec_fetch_site is not None and sec_fetch_site != 'same-origin')
        ):
          message = 'Same-origin requests only.'
          if public_origin is not None:
            message += f' Open the editor at {public_origin}/'
          self._send_json(
              {
                  'error': {
                      'code': 'origin',
                      'message': message,
                  }
              },
              403,
          )
          return
        try:
          length = int(self.headers.get('Content-Length', 0))
          if not 0 < length <= 1024 * 1024:
            raise ValueError('Body must be 1 byte to 1 MiB.')
          if self.headers.get_content_type() != 'application/json':
            raise ValueError('Send application/json.')
          body = json.loads(self._operation_body.decode('utf-8'))
          if joining:
            assert browser_sessions is not None
            if (
                not isinstance(body, dict)
                or set(body) != {'label', 'role'}
                or not all(isinstance(x, str) for x in body.values())
            ):
              raise ValueError('Join requires label and role strings.')
            with service.lock:
              result = browser_sessions.request(
                  self._request_audience, body['label'], body['role']
              )
              service.publish({'kind': 'browser.join_requested'})
            self._send_json(result)
          else:
            self._send_json(service.dispatch(self._request_audience, body))
        except operation_service_lib.OperationError as error:
          self._send_json(
              {'error': {'code': error.code, 'message': str(error)}}, 409
          )
        except (ValueError, TypeError, UnicodeError, RecursionError):
          self._send_json(
              {
                  'error': {
                      'code': 'invalid_request',
                      'message': 'Invalid JSON operation request.',
                  }
              },
              400,
          )

      def _serve_html(self, html_content: str | None = None) -> None:
        """Serve the visualization HTML."""
        self.send_response(200)
        self.send_header('Content-type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(
            (
                server.html_content if html_content is None else html_content
            ).encode('utf-8')
        )

      def _serve_status(self) -> None:
        """Serve current simulation status."""
        self._send_json(server.get_status())

      def _serve_server_sent_events(self) -> None:
        """Stream retained updates using the configured audience."""
        self.close_connection = True
        service = operation_service
        client = (
            service.subscribe(self._request_audience, notifications_only=True)
            if service is not None
            else server.subscribe_to_events()
        )
        try:
          self.send_response(200)
          self.send_header('Content-type', 'text/event-stream')
          self.send_header('Cache-Control', 'no-cache')
          self.send_header('Connection', 'keep-alive')
          self.end_headers()
          while not stopping.is_set():
            try:
              message = client.get(timeout=1)
              if service is not None:
                # Re-resolve the principal at delivery, not just subscribe time.
                # A pending wakeup carries no old/private snapshot.
                message = (
                    'data: '
                    + json.dumps(service.snapshot(self._request_audience))
                    + '\n\n'
                )
              self.wfile.write(message.encode('utf-8'))
            except queue.Empty:
              self.wfile.write(b': keepalive\n\n')
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
          pass
        finally:
          # send_header('Connection', 'keep-alive') clears this flag. Close the
          # old transport once streaming ends, including after listener restart.
          self.close_connection = True
          if service is not None:
            service.unsubscribe(client)
          else:
            with server.server_sent_events_lock:
              if client in server.server_sent_events_queues:
                server.server_sent_events_queues.remove(client)

      def _handle_project(self) -> None:
        """Initial-project requests do not use the runtime-state endpoint."""
        try:
          length = int(self.headers.get('Content-Length', 0))
          if not 0 < length <= 1024 * 1024:
            self.close_connection = True
            raise ValueError(
                'Project request must be between 1 byte and 1 MiB.'
            )
          request = json.loads(self.rfile.read(length).decode('utf-8'))
          if self.path == '/project/run':
            result = server.run_project(
                request['revision'], request.get('requested_steps')
            )
          else:
            result = server.replace_project(
                request['text'], request['revision']
            )
          self._send_json(result)
        except (
            KeyError,
            ValueError,
            TypeError,
            UnicodeError,
            RecursionError,
        ) as error:
          self._send_json({'error': str(error)}, 400)

      def _handle_set_component_state(self) -> None:
        """Handle POST /cmd/set_component_state for dynamic editing."""
        try:
          try:
            content_length = int(self.headers.get('Content-Length', 0))
          except ValueError:
            content_length = 0
          body = self.rfile.read(content_length)
          # Consume the framed request before replying, even when editing is
          # unavailable. Closing with unread body bytes can reset the socket
          # before the client has received the JSON error response.
          if not server.step_controller.is_paused:
            self._send_json({
                'status': 'error',
                'message': 'Simulation must be paused to edit state.',
            })
            return

          if server.simulation is None:
            self._send_json({
                'status': 'error',
                'message': 'No simulation instance available.',
            })
            return

          data = json.loads(body.decode('utf-8'))

          entity_name = data['entity_name']
          component_name = data['component_name']
          key = data['key']
          value = data['value']

          server.simulation.set_component_dynamic_state(
              entity_name=entity_name,
              component_name=component_name,
              key=key,
              value=value,
          )

          # Broadcast updated entity info so inspector refreshes
          checkpoint_data = server.simulation.make_checkpoint_data()
          server.broadcast_entity_info(checkpoint_data)

          print(
              f'[SERVER] Updated dynamic state: {entity_name}.'
              f'{component_name}.{key}'
          )
          self._send_json({
              'status': 'ok',
              'message': f'Updated {entity_name}.{component_name}.{key}',
          })
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
          print(f'[SERVER] Error setting component state: {e}')
          self._send_json({'status': 'error', 'message': str(e)})

      def _send_json(
          self,
          data: dict[str, Any],
          status: int = 200,
          extra_headers: dict[str, str] | None = None,
      ) -> None:
        """Send JSON response."""
        self.send_response(status)
        self.send_header('Content-type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        if extra_headers:
          for header_name, header_value in extra_headers.items():
            self.send_header(header_name, header_value)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))

    return Handler

  def start(self) -> None:
    """Start the HTTP server in a background thread."""
    if self._server is not None:
      raise RuntimeError('Server is already running.')
    self._stopping = threading.Event()
    handler = self._create_handler()
    self._server = http.server.ThreadingHTTPServer(
        (self._host, self._port), handler
    )
    self._server_thread = threading.Thread(target=self._server.serve_forever)
    self._server_thread.daemon = True
    self._server_thread.start()
    print(f'Simulation server running at http://localhost:{self._port}')

  def stop(self) -> None:
    """Stop the HTTP server."""
    self._stopping.set()
    if self._server:
      self._server.shutdown()
      self._server.server_close()
      self._server = None
    if self._server_thread:
      self._server_thread.join(timeout=5)
      self._server_thread = None
