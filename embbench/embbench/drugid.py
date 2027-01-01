"""Sorgudan ilaç adı tanıma (gerçek sistemdeki "ilaç tanıma filtresi" için).

ÖNEMLİ: yalnızca sorgu metnini ve korpustaki ilaç listesini kullanır; altın etiketteki drug_id'ye BAKMAZ.
Bu yüzden filtreli modun skorları gerçek sistemin davranışına yakındır, tanıma hataları da skora yansır.

Yöntem:
  1. Her ilacın marka anahtarı: marka alanı ya da ilaç adının ilk rakam/form kelimesine kadar olan kısmı
     (Türkçe harfler katlanır, noktalama atılır: "PİO-MET" == "pio met" == "piomet").
  2. Sorgu token'larının 1-4'lük pencereleri birleştirilip anahtarlarla eşleşir. "ketinelin" gibi ekli halleri
     de yakalar (anahtar >=5 karakter ve ek <=4 karakter ise).
  3. Aynı markanın farklı dozları varsa sorgudaki rakamlarla daraltılır ("24 mg" -> 24 mg'lık ürün).
     Rakam yoksa ya da hiçbiriyle eşleşmiyorsa markanın tüm ürünleri kalır.
Bilinen sınırlar: yazım hatalı marka ("ketnel"), marka adı olmayan sorgular ("bahar alerjisi için ne iyi gelir?")
ve etken madde ile soru tanınmaz; bu durumda filtre uygulanmaz (filtresiz aramaya düşülür).
"""
from __future__ import annotations

import re
from collections import defaultdict

from .data import Drug
from .queries import fold

_TOK = re.compile(r"[a-z0-9]+")
_STOP = {"mg", "ml", "mcg", "g", "iu", "film", "kapli", "tablet", "tb", "kapsul", "krem", "jel", "merhem", "surup",
         "ampul", "flakon", "enjeksiyon", "enjeksiyonluk", "cozelti", "solusyon", "sprey", "damla", "pomad",
         "supozituvar", "ovul", "draje", "toz", "susp", "suspansiyon", "emulsiyon", "i", "m", "v", "iv", "im"}


def toks(s: str) -> list[str]:
    return _TOK.findall(fold(s))


def _derived_brand(name: str) -> list[str]:
    out = []
    for t in toks(name):
        if t.isdigit() or t in _STOP:
            break
        out.append(t)
    return out


class DrugRecognizer:
    def __init__(self, drugs: list[Drug], max_window: int = 4):
        self.max_window = max_window
        self.groups: dict[str, list[Drug]] = defaultdict(list)
        self.nums: dict[str, set] = {}
        for d in drugs:
            keys = set()
            for cand in (toks(d.brand) if d.brand else [], _derived_brand(d.drug_name)):
                k = "".join(cand)
                if len(k) >= 3:
                    keys.add(k)
            for k in keys:
                self.groups[k].append(d)
            self.nums[d.drug_id] = {t for t in toks(d.drug_name) if t.isdigit()}

    def _lookup(self, w: str) -> str | None:
        if w in self.groups:
            return w
        for L in range(len(w) - 1, max(4, len(w) - 5), -1):  # ek (<=4 karakter) kırp, anahtar >=5 karakter
            if w[:L] in self.groups:
                return w[:L]
        return None

    def detect(self, query: str) -> list[list[str]]:
        """Sorguda geçen her marka için daraltılmış drug_id listesi; sorgudaki sıraya göre."""
        t = toks(query)
        qnums = {x for x in t if x.isdigit()}
        used, found = set(), []
        for n in range(min(self.max_window, len(t)), 0, -1):
            for i in range(len(t) - n + 1):
                if any(j in used for j in range(i, i + n)):
                    continue
                key = self._lookup("".join(t[i:i + n]))
                if key:
                    used.update(range(i, i + n))
                    found.append((i, key))
        out, seen = [], set()
        for _, key in sorted(found):
            if key in seen:
                continue
            seen.add(key)
            ds = self.groups[key]
            if qnums and len(ds) > 1:
                scores = [len(qnums & self.nums[d.drug_id]) for d in ds]
                best = max(scores)
                if best > 0:
                    ds = [d for d, s in zip(ds, scores) if s == best]
            out.append([d.drug_id for d in ds])
        return out
