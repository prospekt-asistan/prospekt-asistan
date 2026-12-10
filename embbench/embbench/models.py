"""Embedding model sarmalayıcıları. Hepsi aynı arayüzü verir:

    emb = build_model(cfg)                       # cfg: configs/bench.yaml içindeki model girdisi
    out = emb.encode(texts, kind="query"|"passage")   -> EmbOut(dense, sparse)

- Dense vektörler L2-normalize edilir (cosine = dot product).
- sparse: scipy CSR (BGE-M3 lexical weights ya da TF-IDF baseline).
- kind="query" / "passage" ayrımı e5 / Qwen3 gibi prefix isteyen modeller için şart.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp


@dataclass
class EmbOut:
    dense: np.ndarray | None = None
    sparse: sp.csr_matrix | None = None


def _l2(x: np.ndarray) -> np.ndarray:
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


class SentenceTransformerEmbedder:
    """e5, Qwen3-Embedding, gte, jina, nomic... (BGE-M3 yalnızca dense kullanılacaksa da olur)."""

    def __init__(self, cfg: dict):
        import torch
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        kw = {"trust_remote_code": cfg.get("trust_remote_code", False)}
        self.model = SentenceTransformer(cfg["hf_id"], device=dev, **kw)
        if dev == "cuda" and cfg.get("fp16", True):
            self.model = self.model.half()
        self.model.max_seq_length = cfg.get("max_seq_length", 512)
        self.qp, self.pp = cfg.get("query_prefix", ""), cfg.get("passage_prefix", "")
        self.bs = cfg.get("batch_size", 32)

    def encode(self, texts: list[str], kind: str) -> EmbOut:
        pre = self.qp if kind == "query" else self.pp
        v = self.model.encode(
            [pre + t for t in texts], batch_size=self.bs, normalize_embeddings=True,
            show_progress_bar=len(texts) > 200, convert_to_numpy=True,
        )
        return EmbOut(dense=v.astype(np.float32))


class BGEM3Embedder:
    """BGE-M3: dense + sparse (lexical weights). pip install FlagEmbedding"""

    VOCAB = 250002

    def __init__(self, cfg: dict):
        from FlagEmbedding import BGEM3FlagModel

        self.cfg = cfg
        self.model = BGEM3FlagModel(cfg.get("hf_id", "BAAI/bge-m3"), use_fp16=cfg.get("fp16", True))
        self.bs = cfg.get("batch_size", 32)
        self.max_len = cfg.get("max_seq_length", 512)

    def encode(self, texts: list[str], kind: str) -> EmbOut:
        r = self.model.encode(
            texts, batch_size=self.bs, max_length=self.max_len,
            return_dense=True, return_sparse=True, return_colbert_vecs=False,
        )
        rows, cols, vals = [], [], []
        for i, lw in enumerate(r["lexical_weights"]):
            for tok, w in lw.items():
                rows.append(i); cols.append(int(tok)); vals.append(float(w))
        S = sp.csr_matrix((vals, (rows, cols)), shape=(len(texts), self.VOCAB), dtype=np.float32)
        return EmbOut(dense=_l2(np.asarray(r["dense_vecs"], dtype=np.float32)), sparse=S)


class TfidfBaseline:
    """Model değil: leksikal alt sınır. Hiçbir embedding bunun altında kalmamalı.
    Aynı zamanda GPU/model indirmeden harness'i test etmek için kullanılır."""

    def __init__(self, cfg: dict):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True, min_df=1
        )
        self.fitted = False

    def encode(self, texts: list[str], kind: str) -> EmbOut:
        if not self.fitted:  # ilk çağrı passage (corpus) olmalı
            assert kind == "passage", "Önce corpus encode edilmeli"
            X = self.vec.fit_transform(texts)
            self.fitted = True
        else:
            X = self.vec.transform(texts)
        return EmbOut(sparse=X.tocsr().astype(np.float32))


KINDS = {"st": SentenceTransformerEmbedder, "bgem3": BGEM3Embedder, "tfidf": TfidfBaseline}


def build_model(cfg: dict):
    return KINDS[cfg["kind"]](cfg)
