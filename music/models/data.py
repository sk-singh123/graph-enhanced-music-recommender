"""Training matrices aligned to the serving bundle's song positions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse


@dataclass
class Interactions:
    """Users × songs matrix; columns are bundle positions (sorted track ids)."""
    matrix: sparse.csr_matrix          # confidence-weighted (log1p playcount)
    binary: sparse.csr_matrix          # 1 where the user played the song
    user_ids: np.ndarray
    item_ids: list[str]

    @property
    def listeners(self) -> np.ndarray:
        return np.asarray(self.binary.sum(axis=0)).ravel()


def load_training(artifacts: str | Path, item_ids: list[str]) -> Interactions:
    table = pq.read_table(Path(artifacts) / 'interactions' / 'split=train', columns=['user_id', 'track_id', 'playcount'])
    users = pc.dictionary_encode(table['user_id']).combine_chunks()
    tracks = pc.dictionary_encode(table['track_id']).combine_chunks()
    position = {key: i for i, key in enumerate(item_ids)}
    track_map = np.asarray([position.get(k, -1) for k in tracks.dictionary.to_pylist()], dtype=np.int64)
    cols = track_map[tracks.indices.to_numpy()]
    rows = users.indices.to_numpy().astype(np.int64)
    plays = table['playcount'].to_numpy().astype(np.float32)
    keep = cols >= 0
    shape = (len(users.dictionary), len(item_ids))
    confidence = sparse.csr_matrix((np.log1p(plays[keep]), (rows[keep], cols[keep])), shape=shape, dtype=np.float32)
    binary = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.float32), (rows[keep], cols[keep])), shape=shape)
    confidence.sum_duplicates(); binary.sum_duplicates(); binary.data[:] = 1
    return Interactions(confidence, binary, np.asarray(users.dictionary.to_pylist()), item_ids)
