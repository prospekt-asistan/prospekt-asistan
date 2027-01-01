"""Temiz KT JSON'unu TİTCK metadata'sıyla kt_pdf dosya adı üzerinden birleştirir.

Eşleştirme anahtarı: drug["pdf_filename"] == metadata["kt_pdf"]
(İlaç adıyla eşleştirme güvenilmez: metadata'da 247 isim birden fazla kayıtta geçiyor.)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SECTION_ORDER = [
    "header",
    "1_nedir_ve_ne_icin_kullanilir",
    "2_kullanmadan_once_dikkat",
    "3_nasil_kullanilir",
    "4_olasi_yan_etkiler",
    "5_saklanmasi",
]


@dataclass
class Drug:
    drug_id: str
    pdf_filename: str
    drug_name: str
    brand: str
    sections: dict[str, str]
    titck_id: int | None = None
    element: str = ""  # etken madde (metadata'dan)
    firm: str = ""  # firma (metadata'dan)
    extra: dict = field(default_factory=dict)


def load_metadata(path: str | Path) -> dict[str, dict]:
    rows = json.load(open(path, encoding="utf-8"))
    by_pdf: dict[str, dict] = {}
    for r in rows:
        k = r.get("kt_pdf")
        if k:
            by_pdf[k] = r
    return by_pdf


def load_drugs(clean_json: str | Path, metadata_json: str | Path | None = None) -> list[Drug]:
    """clean_json: {"drugs": [...]} ya da doğrudan liste olabilir."""
    raw = json.load(open(clean_json, encoding="utf-8"))
    items = raw["drugs"] if isinstance(raw, dict) else raw
    meta = load_metadata(metadata_json) if metadata_json else {}
    drugs: list[Drug] = []
    missing = 0
    for it in items:
        m = meta.get(it["pdf_filename"])
        if metadata_json and m is None:
            missing += 1
        drugs.append(
            Drug(
                drug_id=it["drug_id"],
                pdf_filename=it["pdf_filename"],
                drug_name=(m or {}).get("name") or it.get("drug_name", ""),
                brand=it.get("brand", ""),
                sections=it["sections"],
                titck_id=(m or {}).get("id"),
                element=(m or {}).get("element") or it.get("active_ingredient", ""),
                firm=(m or {}).get("firm_name") or it.get("firm", ""),
                extra={"verified": it.get("verified"), "has_tables": it.get("has_tables")},
            )
        )
    if missing:
        print(f"[data] UYARI: {missing} ilaç metadata'da kt_pdf ile eşleşmedi")
    return drugs


def subset_by_element(drugs: list[Drug], n: int, seed: int = 0, must_include: set | None = None) -> list[Drug]:
    """~n ilaçlık alt küme. Etken madde gruplarını BÜTÜN alır, böylece jenerik/benzer ilaç
    karışıklığı (zor negatifler) benchmark'ta korunur."""
    import random
    from collections import defaultdict

    groups = defaultdict(list)
    for d in drugs:
        groups[d.element or d.drug_id].append(d)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    must = must_include or set()
    out: list[Drug] = [d for d in drugs if d.drug_id in must]  # soru setindeki ilaçlar + eşdeğerleri hep dahil
    for k in keys:
        if len(out) >= n:
            break
        out += [d for d in groups[k] if d.drug_id not in must]
    return out


def load_friend_chunks(chunks_jsonl: str | Path, drugs_jsonl: str | Path, embed_field: str | None = None):
    """Arkadaşın pipeline çıktısını (chunks.jsonl + drugs.jsonl) olduğu gibi corpus yapar:
    böylece üretimdeki chunking'le birebir ölçüm yapılır.
    Beklenen alanlar: chunk -> chunk_id, drug_id, text, section_title ("3. Nasıl kullanılır" gibi);
    drug -> drug_id, drug_name, active_ingredient.
    embed_field: vektöre çevrilecek metnin alan adı (örn. 'embed_text' = önekli metin). Boşsa 'text' kullanılır.
    Metrik/ilgililik her zaman ham 'text' üzerinden hesaplanır."""
    from .chunking import Chunk

    drugs_raw = [json.loads(l) for l in open(drugs_jsonl, encoding="utf-8") if l.strip()]
    drugs = [Drug(drug_id=d["drug_id"], pdf_filename=d.get("pdf_filename", ""), drug_name=d["drug_name"],
                  brand=d.get("brand", ""), sections={}, element=d.get("active_ingredient", ""),
                  firm=d.get("firm", "")) for d in drugs_raw]
    el = {d.drug_id: d for d in drugs}
    chunks = []
    for i, l in enumerate(open(chunks_jsonl, encoding="utf-8")):
        if not l.strip():
            continue
        c = json.loads(l)
        m = re.match(r"\s*(\d)\.", c.get("section_title", ""))
        if c.get("section_key") in SECTION_ORDER:  # onların chunks.jsonl'inde doğrudan var
            sec = c["section_key"]
        else:
            sec = SECTION_ORDER[int(m.group(1))] if m and 1 <= int(m.group(1)) <= 5 else "header"
        d = el.get(c["drug_id"])
        et = c.get(embed_field) if embed_field else None
        if embed_field and et is None:
            raise KeyError(f"chunks.jsonl satırında '{embed_field}' alanı yok (chunk_id={c['chunk_id']})")
        chunks.append(Chunk(c["chunk_id"], c["drug_id"], sec, i, c["text"], et or c["text"],
                            d.element if d else "", d.drug_name if d else ""))
        if d is not None:
            d.sections.setdefault(sec, "")
    return drugs, chunks
