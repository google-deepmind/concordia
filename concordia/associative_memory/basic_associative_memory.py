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


"""An associative memory with basic retrieval methods."""

from collections.abc import Callable, Iterable, Sequence
import io
import threading

from concordia.typing import entity_component
import numpy as np
import pandas as pd


StringIO = io.StringIO

# Target size of one temporary matrix, independent of the bank's length.
_COSINE_BATCH_BYTES = 256 * 1024


def _cosine_scores(query: np.ndarray, embeddings: pd.Series) -> pd.Series:
  """Scores stored vectors against an already normalized query."""
  # Keep the per-vector conversions for mixed dtypes, restored lists, and
  # NumPy 1.x. Stacking mixed precision rows changes their normalization.
  def score_one(vector):
    vector = np.asarray(vector)
    norm = np.linalg.norm(vector)
    return np.dot(query, vector / norm) if norm > 0 else 0.0

  if (
      not hasattr(np, 'vecdot')
      or query.ndim != 1
      or query.dtype not in (np.float32, np.float64)
      or len(embeddings) < 32
  ):
    return embeddings.apply(score_one)

  # Work on a temporary copy of one chunk, never the stored embeddings.
  # vecdot reduces each row independently, including for the squared norms.
  vectors = embeddings.to_numpy()
  scores = np.empty(len(vectors), dtype=query.dtype)
  batch_size = max(1, _COSINE_BATCH_BYTES // max(query.nbytes, 1))
  for start in range(0, len(vectors), batch_size):
    batch = vectors[start : start + batch_size]
    if not all(
        isinstance(row, np.ndarray)
        and row.dtype == query.dtype
        and row.shape == query.shape
        for row in batch
    ):
      return embeddings.apply(score_one)
    matrix = np.array(batch.tolist())
    norms = np.sqrt(np.vecdot(matrix, matrix))
    valid = norms > 0
    np.divide(matrix, norms[:, None], out=matrix, where=valid[:, None])
    block_scores = np.vecdot(query, matrix)
    block_scores[~valid] = 0.0
    scores[start : start + len(batch)] = block_scores
  return pd.Series(scores, index=embeddings.index)


class AssociativeMemoryBank:
  """Class that implements associative memory."""

  def __init__(
      self,
      sentence_embedder: Callable[[str], np.ndarray] | None = None,
      allow_duplicates: bool = False,
  ):
    """Constructor.

    Args:
      sentence_embedder: text embedding model, if None then skip setting the
        embedder on initialization of the object. It still must be set before
        calling `add` or `retrieve` methods.
      allow_duplicates: if True, allow adding duplicate entries to the memory.
        This is useful for Game Master memories where the same action may recur
        across different rounds.
    """
    self._memory_bank_lock = threading.Lock()
    self._embedder = sentence_embedder
    self._allow_duplicates = allow_duplicates

    self._memory_bank = pd.DataFrame(columns=['text', 'embedding'])
    self._stored_hashes = set()
    self._pending_memories = []  # Batch accumulator for performance

  def get_state(self) -> entity_component.ComponentState:
    """Converts the AssociativeMemory to a dictionary."""

    with self._memory_bank_lock:
      self._flush_pending()
      output = {
          'stored_hashes': list(self._stored_hashes),
          'memory_bank': self._memory_bank.to_json(),
      }
    return output

  def set_state(self, state: entity_component.ComponentState) -> None:
    """Sets the AssociativeMemory from a dictionary."""

    with self._memory_bank_lock:
      self._memory_bank = pd.read_json(StringIO(state['memory_bank']))  # pyrefly: ignore[bad-argument-type]
      # String hashes vary between Python processes. Rebuild duplicate keys
      # from the restored text rather than reusing the writer's hashes.
      self._stored_hashes = {
          hash((text,)) for text in self._memory_bank['text']
      }
      self._pending_memories.clear()  # Clear any pending on state restore

  def _flush_pending(self) -> None:
    """Flushes pending memories to the DataFrame.

    This method should be called with _memory_bank_lock held.
    """
    if self._pending_memories:
      new_df = pd.DataFrame(self._pending_memories)
      self._memory_bank = pd.concat(
          [self._memory_bank, new_df], ignore_index=True
      )
      self._pending_memories.clear()

  def add(
      self,
      text: str,
  ) -> None:
    """Adds nonduplicated entries (time, text, tags, importance) to the memory.

    Args:
      text: what goes into the memory
    """
    if not self._embedder:
      raise ValueError('Embedder must be set before calling `add` method.')

    # Remove all newline characters from memories.
    text = text.replace('\n', ' ')

    contents = {
        'text': text,
    }
    hashed_contents = hash(tuple(contents.values()))

    with self._memory_bank_lock:
      if not self._allow_duplicates and hashed_contents in self._stored_hashes:
        return

      derived = {'embedding': self._embedder(text)}
      memory_row = contents | derived
      self._pending_memories.append(memory_row)
      self._stored_hashes.add(hashed_contents)

  def extend(
      self,
      texts: Iterable[str],
  ) -> None:
    """Adds the texts to the memory.

    Args:
      texts: list of strings to add to the memory
    """
    for text in texts:
      self.add(text)

  def get_data_frame(self) -> pd.DataFrame:
    with self._memory_bank_lock:
      self._flush_pending()
      return self._memory_bank.copy()

  def _get_top_k_cosine(self, x: np.ndarray, k: int):
    """Returns the top k most cosine similar rows to an input vector x.

    Zero-norm query or memory embeddings have similarity zero.

    Args:
      x: The input vector.
      k: The number of rows to return.

    Returns:
      Rows, sorted by cosine similarity in descending order.
    """
    x = np.asarray(x)
    x_norm = np.linalg.norm(x)
    x = x / x_norm if x_norm > 0 else np.zeros_like(x)

    with self._memory_bank_lock:
      self._flush_pending()
      cosine_similarities = _cosine_scores(x, self._memory_bank['embedding'])

      # Sort the cosine similarities in descending order.
      cosine_similarities = cosine_similarities.sort_values(ascending=False)

      # Return the top k rows.
      return self._memory_bank.iloc[cosine_similarities.head(k).index]

  def _pd_to_text(
      self,
      data: pd.DataFrame,
  ) -> Sequence[str]:
    """Formats a dataframe into list of strings.

    Args:
      data: the dataframe to process

    Returns:
      A list of strings, one for each memory
    """
    if data.empty:
      return []
    output = data['text']

    return output.tolist()

  def retrieve_associative(
      self,
      query: str,
      k: int = 1,
  ) -> Sequence[str]:
    """Retrieve memories associatively.

    Args:
      query: a string to use for retrieval
      k: how many memories to retrieve

    Returns:
      List of strings corresponding to memories, sorted by cosine similarity
    """
    if not self._embedder:
      raise ValueError('Embedder must be set before calling the '
                       '`retrieve_associative` method.')

    if k <= 0:
      raise ValueError('Limit must be positive.')

    query_embedding = self._embedder(query)

    data = self._get_top_k_cosine(query_embedding, k)

    return self._pd_to_text(data)

  def scan(self, selector_fn: Callable[[str], bool]):
    """Retrieve memories that match the selector function.

    Args:
      selector_fn: a function that takes a string and returns a boolean
        indicating whether the string matches the selector

    Returns:
      List of strings corresponding to memories, sorted by recency
    """
    with self._memory_bank_lock:
      self._flush_pending()
      if self._memory_bank.empty:
        return []
      is_selected = self._memory_bank['text'].apply(selector_fn)
      data = self._memory_bank[is_selected]
    return self._pd_to_text(data)

  def retrieve_recent(
      self,
      k: int = 1,
  ) -> Sequence[str]:
    """Retrieve memories by recency.

    Args:
      k: number of entries to retrieve

    Returns:
      List of strings corresponding to memories, sorted by recency
    """
    if k <= 0:
      raise ValueError('Limit must be positive.')

    with self._memory_bank_lock:
      self._flush_pending()
      if self._memory_bank.empty:
        return []
      return self._pd_to_text(self._memory_bank.iloc[-k:])

  def __len__(self):
    """Returns the number of entries in the memory bank.

    Since memories cannot be deleted, the length cannot decrease, and can be
    used to check if the contents of the memory bank have changed.
    """
    with self._memory_bank_lock:
      self._flush_pending()
      return len(self._memory_bank)

  def get_all_memories_as_text(
      self,
  ) -> Sequence[str]:
    """Returns all memories in the memory bank as a sequence of strings."""
    memories_data_frame = self.get_data_frame()
    texts = self._pd_to_text(memories_data_frame)
    return texts

  def set_embedder(self, embedder: Callable[[str], np.ndarray]):
    """Sets the embedder for the memory bank."""
    self._embedder = embedder
