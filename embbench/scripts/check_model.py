"""Bir modelin vektörlerini tanılar: kaç vektör üretti, NaN var mı, kendi kendine benzerlik doğru mu.
  python scripts/check_model.py --config configs/parity.yaml --model qwen3-embedding-0.6b
"""
import argparse, sys, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from embbench.models import build_model

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--model", required=True)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
m = next(x for x in cfg["models"] if x["name"] == a.model)
emb = build_model(m)
texts = [f"Örnek paragraf numara {i}: ilacın kullanımı ve dozu hakkında bilgi." for i in range(700)]
o = emb.encode(texts, "passage")
print("verilen metin: 700 | dönen vektör:", o.dense.shape)
print("NaN var mı:", bool(np.isnan(o.dense).any()), "| dtype:", o.dense.dtype)
q = emb.encode(["ilacın dozu nedir"], "query")
s = (q.dense @ o.dense.T)[0]
print("skor aralığı:", float(s.min()), float(s.max()))
