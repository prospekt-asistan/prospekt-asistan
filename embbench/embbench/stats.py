"""Chunk uzunluğu ve token istatistikleri.

Kırpılma (truncation): model max_seq_length'ten uzun chunk'ın sonu embedding'e HİÇ girmez; kanıt cümlesi
sondaysa model onu görmeden aranır. Bu yüzden token uzunluğunu modelin KENDİ tokenizer'ıyla ölçeriz
(passage prefix'i ve chunk prefix'i dahil, çünkü embedding'e giren metin budur).
"""
from __future__ import annotations

import numpy as np

CHAR_BUCKETS = [(0, 500, "a:<500"), (500, 900, "b:500-900"), (900, 1300, "c:900-1300"), (1300, 10**9, "d:>1300")]


def char_bucket(n: float) -> str:
    return next(lbl for lo, hi, lbl in CHAR_BUCKETS if lo <= n < hi)


def char_stats(chunks) -> dict:
    L = np.array([len(c.text) for c in chunks])
    return {"n_chunks": len(L), "chars_p50": float(np.percentile(L, 50)), "chars_p90": float(np.percentile(L, 90)),
            "chars_max": int(L.max())}


def token_stats(model_cfg: dict, texts: list[str]):
    """(istatistik sözlüğü, token uzunlukları dizisi) ya da tokenizer yoksa (None, None)."""
    if model_cfg["kind"] == "tfidf":
        return None, None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_cfg["hf_id"], trust_remote_code=model_cfg.get("trust_remote_code", False))
        pre = model_cfg.get("passage_prefix", "")
        lens = np.array([len(x) for x in tok([pre + t for t in texts], add_special_tokens=True,
                                            truncation=False)["input_ids"]])
    except Exception as e:  # tokenizer inmediyse benchmark durmasın
        print(f"  UYARI: token istatistiği alınamadı ({type(e).__name__}: {e})")
        return None, None
    mx = model_cfg.get("max_seq_length", 512)
    return ({"tok_p50": float(np.percentile(lens, 50)), "tok_p90": float(np.percentile(lens, 90)),
             "tok_max": int(lens.max()), "max_seq_length": mx, "trunc_pct": float((lens > mx).mean() * 100)}, lens)
