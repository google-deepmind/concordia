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

"""Concurrency helpers."""

from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent import futures
import contextlib
import functools
import sys
from typing import Any, Callable, TypeVar

from absl import logging

_T = TypeVar('_T')


@contextlib.contextmanager
def _executor(**kwargs) -> Iterator[futures.ThreadPoolExecutor]:
  """Context manager for a concurrent.futures.ThreadPoolExecutor.

  On normal __exit__ this context manager will behave like
  `ThreadPoolExecutor.__exit__`: it will block until all running and pending
  threads complete.

  However, on an __exit__ due to an error, the executor will be shutdown
  immediately without waiting for the running futures to complete, and all
  pending futures will be cancelled. This allows errors to quickly propagate to
  the caller.

  Args:
    **kwargs: Forwarded to ThreadPoolExecutor.

  Yields:
    A thread pool executor.
  """
  thread_executor = futures.ThreadPoolExecutor(**kwargs)
  try:
    yield thread_executor
  except BaseException:
    thread_executor.shutdown(wait=False, cancel_futures=True)
    raise
  else:
    thread_executor.shutdown()


def _run_task(key: str, fn: Callable[[], _T]) -> Callable[[], _T]:
  """Returns fn() and logs ordinary exceptions."""
  try:
    return fn()  # pyrefly: ignore[bad-return]
  except Exception:
    logging.exception('Error in task %s', key)
    raise


def _as_completed(
    tasks: Mapping[str, Callable[[], _T]],
    *,
    timeout: float | None = None,
    max_workers: int | None = None,
    executor: futures.ThreadPoolExecutor | None = None,
) -> Iterator[tuple[str, futures.Future[_T]]]:
  """Maps a function to a sequence of values in parallel.

  IMPORTANT: Passed callables must be threadsafe.

  Args:
    tasks: callables to execute (MUST BE THREADSAFE)
    timeout: the maximum number of seconds to wait for all tasks to complete.
    max_workers: them maximum number of parallel jobs. If None will use as many
      workers as there are tasks. Ignored if executor is provided.
    executor: An optional existing ThreadPoolExecutor to use. If None, a new
      one will be created.

  Yields:
    (key, future) as tasks complete.

  Raises:
    TimeoutError: If all the results are not generated before the timeout.
  """
  if not tasks:
    return

  def submit_tasks(exec_):
    return {
        exec_.submit(_run_task, key, task): key for key, task in tasks.items()
    }

  if executor is not None:
    key_by_future = submit_tasks(executor)
    try:
      for future in futures.as_completed(key_by_future, timeout=timeout):
        yield key_by_future[future], future
    finally:
      for future in key_by_future:
        if not future.done():
          future.cancel()
  else:
    if max_workers is None or max_workers > len(tasks):
      max_workers = len(tasks)
    with _executor(max_workers=max_workers) as executor_:
      key_by_future = submit_tasks(executor_)
      for future in futures.as_completed(key_by_future, timeout=timeout):
        yield key_by_future[future], future


def run_tasks(
    tasks: Mapping[str, Callable[[], _T]],
    *,
    timeout: float | None = None,
    max_workers: int | None = None,
    executor: futures.ThreadPoolExecutor | None = None,
) -> Mapping[str, _T]:
  """Runs the callables in parallel, blocks until first failure.

  IMPORTANT: Passed callables must be threadsafe.

  Args:
    tasks: callables to execute (MUST BE THREADSAFE)
    timeout: the maximum number of seconds to wait.
    max_workers: them maximum number of parallel jobs. If None will use as many
      workers as there are tasks. Ignored if executor is provided.
    executor: An optional existing ThreadPoolExecutor to use.

  Returns:
    The results fn(*arg) for arg in args]
    However, the calls will be executed concurrently.

  Raises:
    TimeoutError: If all the results are not generated before the timeout.
    Exception: If any task raises an exception.
  """
  return {
      key: future.result()
      for key, future in _as_completed(
          tasks, timeout=timeout, max_workers=max_workers, executor=executor
      )
  }


def run_tasks_in_background(
    tasks: Mapping[str, Callable[[], _T]],
    *,
    timeout: float | None = None,
    max_workers: int | None = None,
    executor: futures.ThreadPoolExecutor | None = None,
) -> tuple[Mapping[str, _T], Mapping[str, BaseException]]:
  """Runs the callables in parallel, blocks until all complete.

  IMPORTANT: Passed callables must be threadsafe.

  Args:
    tasks: callables to execute (MUST BE THREADSAFE)
    timeout: the maximum number of seconds to wait.
    max_workers: them maximum number of parallel jobs. If None will use as many
      workers as there are tasks. Ignored if executor is provided.
    executor: An optional existing ThreadPoolExecutor to use.

  Returns:
    (results, errors): a mappings from key to the result of the callable or the
    exception it raised. Thus if no task raised an error, errors will be empty.
  """
  results = {}
  errors = {}
  try:
    for key, future in _as_completed(
        tasks, timeout=timeout, max_workers=max_workers, executor=executor
    ):
      error = future.exception()
      if error is not None:
        errors[key] = error
      else:
        results[key] = future.result()
  except TimeoutError as error:
    unfinished = tasks.keys() - results.keys() - errors.keys()
    for key in unfinished:
      errors[key] = error
  return results, errors


def run_dynamic_tasks(
    get_tasks: Callable[[], Mapping[str, Callable[[], Any]]],
    *,
    poll_interval: float = 0.05,
    max_workers: int | None = None,
) -> None:
  """Runs a changing set of callables in parallel until all have finished.

  Unlike `run_tasks`, the set of tasks may change while they run: `get_tasks`
  returns the tasks that should be running now, and is called again whenever
  a task finishes and at least every `poll_interval` seconds. A task is
  started the first time its key appears. A finished task is forgotten once
  its key is no longer returned, so the key may later start a new task; while
  its key is still returned it is not started again. Returns once no task is
  running and every key returned by `get_tasks` has a finished task.

  To stop starting tasks (e.g. on termination), make `get_tasks` return no
  tasks; those already running are waited for.

  IMPORTANT: Passed callables and `get_tasks` must be threadsafe.

  Args:
    get_tasks: Returns the callables (MUST BE THREADSAFE) that should be
      running now, by key.
    poll_interval: The longest time, in seconds, between calls to `get_tasks`
      while tasks run.
    max_workers: The maximum number of tasks running at once; tasks beyond it
      wait for a free worker. If None, every task gets a worker. Workers are
      reused once their task finishes.

  Raises:
    Exception: If any task raises an exception. The other tasks are not
      waited for.
  """
  started: dict[str, futures.Future[Any]] = {}
  with _executor(max_workers=max_workers or sys.maxsize) as executor:
    while True:
      tasks = get_tasks()
      for key, future in list(started.items()):
        if future.done():
          future.result()  # Raises the task's error, if it failed.
          if key not in tasks:
            del started[key]
      new_keys = [key for key in tasks if key not in started]
      for key in new_keys:
        started[key] = executor.submit(_run_task, key, tasks[key])
      running = [future for future in started.values() if not future.done()]
      if running:
        futures.wait(
            running, timeout=poll_interval, return_when=futures.FIRST_COMPLETED
        )
      elif not new_keys:
        for future in started.values():
          future.result()  # Raises the error of a task that just failed.
        return


def map_parallel(
    fn: Callable[..., _T],
    *args: Collection[Any],
    timeout: float | None = None,
    max_workers: int | None = None,
    executor: futures.ThreadPoolExecutor | None = None,
) -> Sequence[_T]:
  """Runs `map(*args)` in parallel.

  IMPORTANT: Passed callables must be threadsafe.

  Args:
    fn: function to execute (MUST BE THREADSAFE)
    *args: arguments to pass to function.
    timeout: the maximum number of seconds to wait.
    max_workers: them maximum number of parallel jobs. If None, will use as many
      workers as there are arguments. Ignored if executor is provided.
    executor: An optional existing ThreadPoolExecutor to use.

  Returns:
    [fn(arg0, arg1, ...) for arg0, arg1, ...  in zip(*args)]
    However, the calls will be executed concurrently.

  Raises:
    TimeoutError: If all the results are not generated before the timeout.
    Exception: If fn(*args) raises for any values.
  """
  tasks = {
      str(n): functools.partial(fn, *arg)
      for n, arg in enumerate(zip(*args, strict=True))
  }
  results = run_tasks(
      tasks, timeout=timeout, max_workers=max_workers, executor=executor
  )
  return [results[key] for key in tasks]
