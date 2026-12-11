"""Tam (exact) arama: ANN gürültüsü olmadan embedding kalitesini ölçmek için."""
from __future__ import annotations

import numpy as np

from .models import EmbOut

MODES = {  # (dense ağırlığı, sparse ağırlığı)
    "dense": (1.0, 0.0),
    "sparse": (0.0, 1.0),
    "hybrid": (1.0, 0.3),  # BGE-M3 makalesindeki dense + 0.3*sparse
}


def available_modes(c: EmbOut) -> list[str]:
    if c.dense is not None and c.sparse is not None:
        return ["dense", "sparse", "hybrid"]
    return ["dense"] if c.dense is not None else ["sparse"]


def search(q: EmbOut, c: EmbOut, mode: str, k: int = 10, batch: int = 256):
    """(indeksler [n_q,k], skorlar [n_q,k]) döndürür; skorlar azalan sırada."""
    wd, ws = MODES[mode]
    n = (q.dense if q.dense is not None else q.sparse).shape[0]
    out = np.zeros((n, k), dtype=np.int64)
    sc_out = np.zeros((n, k), dtype=np.float32)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        score = 0
        if wd and q.dense is not None:
            score = score + wd * (q.dense[s:e] @ c.dense.T)
        if ws and q.sparse is not None:
            score = score + ws * (q.sparse[s:e] @ c.sparse.T).toarray()
        top = np.argpartition(-score, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(score, top, axis=1), axis=1)
        out[s:e] = np.take_along_axis(top, order, axis=1)
        sc_out[s:e] = np.take_along_axis(score, out[s:e], axis=1)
    return out, sc_out
