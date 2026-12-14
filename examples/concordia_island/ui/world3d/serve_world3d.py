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
r"""Lightweight local HTTP server for the Concordia Island 3D world viewer.

Serves `index.html` alongside generated atlas and history files from
`--data_dir` (e.g., `atlas_concordia_island_3d.json`,
`history_synthetic_concordia_island_3d.json`, optional `inst_*.bin` and
`scenes/` cutaway files).

Usage:
  python -m examples.concordia_island.ui.world3d.serve_world3d \
      --data_dir=/tmp/world3d --port=8771
"""

import argparse
import functools
import http.server
import os
import urllib.parse


_VIEWER_DIR = os.path.dirname(os.path.abspath(__file__))


class _World3DHandler(http.server.SimpleHTTPRequestHandler):
  """Serves index.html from this package and data files from data_dir."""

  def __init__(self, *args, data_dir: str, **kwargs):
    self._data_dir = os.path.abspath(data_dir)
    super().__init__(*args, directory=self._data_dir, **kwargs)

  def translate_path(self, path: str) -> str:
    """Routes root/index.html to the viewer HTML and other paths to data_dir."""
    parsed = urllib.parse.urlsplit(path).path
    if parsed in ('/', '/index.html'):
      return os.path.join(_VIEWER_DIR, 'index.html')
    return super().translate_path(path)


def main() -> None:
  """Parses CLI flags and starts the local World3D HTTP server."""
  parser = argparse.ArgumentParser(
      description='Serve the Concordia Island 3D world viewer locally.'
  )
  parser.add_argument(
      '--data_dir',
      default='/tmp/world3d',
      help='Directory containing atlas_*.json and history_*.json files.',
  )
  parser.add_argument(
      '--atlas',
      default='concordia_island_3d',
      help='Atlas id to include in the printed viewer URL.',
  )
  parser.add_argument(
      '--run',
      default='synthetic_concordia_island_3d',
      help='Run id (matches history_<run>.json) for the printed viewer URL.',
  )
  parser.add_argument('--host', default='127.0.0.1', help='Bind host.')
  parser.add_argument('--port', type=int, default=8771, help='Bind port.')
  args = parser.parse_args()

  if not os.path.isdir(args.data_dir):
    raise FileNotFoundError(
        f'Data directory not found: {args.data_dir}. Run make_island_world.py'
        ' first.'
    )

  handler = functools.partial(_World3DHandler, data_dir=args.data_dir)
  server = http.server.ThreadingHTTPServer((args.host, args.port), handler)
  url = (
      f'http://{args.host}:{args.port}/'
      f'?atlas={urllib.parse.quote(args.atlas)}'
      f'&run={urllib.parse.quote(args.run)}'
  )
  print(f'Serving Concordia Island 3D viewer at: {url}', flush=True)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    server.server_close()


if __name__ == '__main__':
  main()
