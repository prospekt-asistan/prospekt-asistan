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


def _merge_groups(score_row: np.ndarray, groups: list[np.ndarray], k: int) -> list[int]:
    """Her ilaç grubundan kendi içinde en iyileri alır, gruplar arasında sırayla (1., 1., 2., 2., ...) birleştirir.
    Böylece 'A ile B' sorusunda iki ilaç da ilk k içinde yer alır."""
    per = [g[np.argsort(-score_row[g])][:k] for g in groups]
    out: list[int] = []
    r = 0
    while len(out) < k and any(r < len(x) for x in per):
        for x in per:
            if r < len(x) and len(out) < k:
                out.append(int(x[r]))
        r += 1
    return out


def search(q: EmbOut, c: EmbOut, mode: str, k: int = 10, batch: int = 256, allowed: list | None = None):
    """(indeksler [n_q,k], skorlar [n_q,k]) döndürür; skorlar azalan sırada.
    allowed: sorgu başına None (filtresiz) ya da ilaç gruplarının chunk indeks dizileri listesi (filtreli).
    Filtreli ilaçların chunk'ı k'dan azsa kalan sıralar filtresiz sonuçlarla doldurulur."""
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
        if allowed is not None:
            for i in range(e - s):
                groups = allowed[s + i]
                if not groups:
                    continue
                sel = _merge_groups(score[i], groups, k)
                if len(sel) < k:  # yeterli filtreli chunk yok: filtresiz sıralamayla tamamla
                    sel += [int(x) for x in out[s + i] if int(x) not in set(sel)][: k - len(sel)]
                out[s + i] = sel
        sc_out[s:e] = np.take_along_axis(score, out[s:e], axis=1)
    return out, sc_out
