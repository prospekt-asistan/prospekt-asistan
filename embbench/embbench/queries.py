"""Soru setleri ve ilgililik (relevance) kuralları.

Tier 0  şablon (otomatik)   : "doğru ilaç + doğru bölüm"
Tier 1  ALTIN (elle yazılmış): kanıt cümlesine bağlı, eşdeğer (kardeş) ilaçlı, cevapsızlar dahil
Tier 2  çoklu ilaç (otomatik): "A ile B birlikte kullanılır mı?"  -> iki ilacın da bölümü gelmeli
Tier 3  gümüş (LLM + onay)   : scripts/gen_llm_questions.py

İlgililik chunk ID'sine DEĞİL (drug_id, bölüm | kanıt cümlesi) bilgisine bağlıdır; chunking ya da veri
versiyonu (ham / temiz) değişse de aynı soru seti geçerli kalır.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rapidfuzz import fuzz

from .chunking import Chunk
from .data import Drug

TEMPLATES: dict[str, list[str]] = {
    "1_nedir_ve_ne_icin_kullanilir": [
        "{b} ne için kullanılır?",
        "{b} hangi hastalıklara iyi gelir?",
        "{b} ne işe yarar?",
    ],
    "2_kullanmadan_once_dikkat": [
        "{b} kimler kullanmamalı?",
        "{b} kullanırken nelere dikkat etmeliyim?",
        "Hamileyken {b} kullanabilir miyim?",
        "{b} ile birlikte hangi ilaçlar kullanılmamalı?",
    ],
    "3_nasil_kullanilir": [
        "{b} nasıl kullanılır?",
        "{b} günde kaç kez alınır?",
        "{b} dozunu unutursam ne yapmalıyım?",
        "{b} çocuklara verilebilir mi?",
    ],
    "4_olasi_yan_etkiler": [
        "{b} yan etkileri nelerdir?",
        "{b} kullandıktan sonra ciddi bir yan etki olursa ne yapmalıyım?",
    ],
    "5_saklanmasi": [
        "{b} nasıl saklanmalı?",
        "{b} kaç derecede saklanır?",
    ],
}

MULTI_TEMPLATES = [
    "{a} ile {b} birlikte kullanılabilir mi?",
    "{a} kullanırken {b} de alabilir miyim?",
    "{a} ve {b} arasında etkileşim var mı?",
]

_ASCII = str.maketrans("ıİğĞüÜşŞöÖçÇ", "iIgGuUsSoOcC")
_FOLD = str.maketrans("ıİğĞüÜşŞöÖçÇâÂîÎûÛ", "iIgGuUsSoOcCaAiIuU")


def fold(s: str) -> str:
    """Türkçe-duyarlı normalizasyon: İ/I/ı farkını ve aksanları siler, küçük harfe çevirir.
    (Python'da 'İ'.lower() iki karakter verir; önce ASCII'ye indirmek bunu önler.)"""
    return re.sub(r"\s+", " ", s.translate(_FOLD).lower()).strip()


@dataclass
class Query:
    qid: str
    text: str
    tier: int
    drug_id: str | None
    section: str | None = None  # hedef bölüm (Tier 0) ya da bilgi amaçlı (Tier 1)
    evidence: str | None = None  # cevabın geçtiği cümle (Tier 1, 3)
    alt_evidence: list = field(default_factory=list)  # aynı soruyu cevaplayan başka cümleler (herhangi biri yeter)
    answerable: bool = True
    equivalent_drug_ids: list = field(default_factory=list)  # aynı bilgiyi içeren kardeş ilaçlar
    targets: list = field(default_factory=list)  # çoklu ilaç: [{"drug_id":..., "section":...}, ...]
    absent_terms: list = field(default_factory=list)  # cevapsız soru korpusta bu terimler yoksa geçerlidir
    meta: dict = field(default_factory=dict)  # variant, tip, dil, kardes_var, doz_ozgu, ocr_suspect ...


def _short_name(d: Drug) -> str:
    """'PIO-MET 15/500 MG FILM TABLET' -> 'PIO-MET' (ilk rakamdan önceki kısım)."""
    base = d.brand.strip() or d.drug_name
    m = re.split(r"\s+\d", base, maxsplit=1)[0].strip()
    return m or base


def _variants(d: Drug) -> dict[str, str]:
    short = _short_name(d)
    return {
        "brand": short.title() if short.isupper() else short,
        "full": d.drug_name.title() if d.drug_name.isupper() else d.drug_name,
        "ascii_lower": short.translate(_ASCII).lower(),
    }


def generate_tier0(drugs: list[Drug], seed: int = 42, per_drug_per_section: int = 1) -> list[Query]:
    rng = random.Random(seed)
    qs: list[Query] = []
    for d in drugs:
        v = _variants(d)
        for sec, temps in TEMPLATES.items():
            if sec not in d.sections:
                continue
            for t in rng.sample(temps, min(per_drug_per_section, len(temps))):
                variant = rng.choices(["brand", "full", "ascii_lower"], weights=[0.5, 0.2, 0.3])[0]
                qs.append(Query(
                    qid=f"t0-{d.drug_id}-{sec[:1]}-{len(qs)}", text=t.format(b=v[variant]), tier=0,
                    drug_id=d.drug_id, section=sec, meta={"variant": variant, "template": t}))
    return qs


def generate_tier2_multi(drugs: list[Drug], n: int = 40, seed: int = 42) -> list[Query]:
    """İki farklı (farklı etken maddeli) ilaç seç; hedef: ikisinin de 'kullanmadan önce dikkat' bölümü
    (etkileşimler orada). Tıbbi doğruluk iddiası yok; yalnızca 'iki ilacın bilgisi de getirilebildi mi'."""
    rng = random.Random(seed)
    pool = [d for d in drugs if "2_kullanmadan_once_dikkat" in d.sections]
    qs: list[Query] = []
    tries = 0
    while len(qs) < n and len(pool) >= 2 and tries < n * 20:
        tries += 1
        a, b = rng.sample(pool, 2)
        if a.element and a.element == b.element:
            continue
        va, vb = _variants(a), _variants(b)
        variant = rng.choice(["brand", "ascii_lower"])
        qs.append(Query(
            qid=f"t2-{len(qs):03d}", text=rng.choice(MULTI_TEMPLATES).format(a=va[variant], b=vb[variant]),
            tier=2, drug_id=a.drug_id,
            targets=[{"drug_id": a.drug_id, "section": "2_kullanmadan_once_dikkat"},
                     {"drug_id": b.drug_id, "section": "2_kullanmadan_once_dikkat"}],
            meta={"variant": variant}))
    return qs


def save_queries(qs: list[Query], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")


def load_queries(path: str | Path) -> list[Query]:
    return [Query(**json.loads(l)) for l in open(path, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- ilgililik
def text_contains(evidence: str, text: str, threshold: float = 85.0, match: str = "fuzzy") -> bool:
    """Kanıt cümlesi chunk'ta geçiyor mu?
    match="raw"  : yalnızca boşluklar normalize, BÜYÜK/küçük harf duyarlı birebir alt dize (arkadaşın degerlendir.py'si)
    match="exact": Türkçe-duyarlı katlanmış (harf büyüklüğü ve aksan farkı yok) birebir alt dize
    match="fuzzy": exact + 25+ karakterlik kanıtlarda OCR/ek farkına karşı bulanık eşleşme (varsayılan)"""
    if match == "raw":
        return re.sub(r"\s+", " ", evidence).strip() in re.sub(r"\s+", " ", text).strip()
    ev, tx = fold(evidence), fold(text)
    if ev in tx:
        return True
    return match == "fuzzy" and len(ev) >= 25 and fuzz.partial_ratio(ev, tx) >= threshold


def is_relevant(q: Query, c: Chunk, lenient: bool = False, match: str = "fuzzy") -> bool:
    """Tek-ilaçlı sorular için. lenient=True: eşdeğer (kardeş) ilaçların aynı bilgiyi içeren chunk'ı da kabul."""
    if not q.answerable or q.targets:
        return False
    if c.drug_id != q.drug_id and not (lenient and c.drug_id in q.equivalent_drug_ids):
        return False
    if q.evidence:
        return any(text_contains(e, c.text, match=match) for e in [q.evidence, *q.alt_evidence])
    return q.section is not None and c.section == q.section


def target_hit(t: dict, c: Chunk) -> bool:
    return c.drug_id == t["drug_id"] and (t.get("section") is None or c.section == t["section"])


def relevant_sets(q: Query, by_drug: dict[str, list[Chunk]], match: str = "fuzzy") -> dict:
    """{'strict': set, 'lenient': set} ya da çoklu ilaçta {'targets': [set, ...]}."""
    if q.targets:
        return {"targets": [{c.chunk_id for c in by_drug.get(t["drug_id"], []) if target_hit(t, c)}
                            for t in q.targets]}
    strict = {c.chunk_id for c in by_drug.get(q.drug_id, []) if is_relevant(q, c, match=match)}
    lenient = set(strict)
    for did in q.equivalent_drug_ids:
        lenient |= {c.chunk_id for c in by_drug.get(did, []) if is_relevant(q, c, lenient=True, match=match)}
    return {"strict": strict, "lenient": lenient}
