"""Bölüm bazlı chunking.

Arkadaşın pipeline'ı: bölüm bazlı, ~1200 karakter. Burada aynı mantığı
parametreli olarak yeniden kuruyoruz ki chunking de bir deney ekseni olabilsin.

- Bölümler satır sınırlarından (alt başlıklar dahil) max_chars'a göre bölünür.
- prefix=True ise her chunk'ın başına "İlaç: ... | Bölüm: ..." eklenir (contextual chunk).
  Embedding'e giden metin budur; ham metin ayrıca `text` alanında kalır.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .data import SECTION_ORDER, Drug

SECTION_LABELS = {
    "header": "Genel bilgi ve içerik",
    "1_nedir_ve_ne_icin_kullanilir": "Ne için kullanılır",
    "2_kullanmadan_once_dikkat": "Kullanmadan önce dikkat edilmesi gerekenler",
    "3_nasil_kullanilir": "Nasıl kullanılır",
    "4_olasi_yan_etkiler": "Olası yan etkiler",
    "5_saklanmasi": "Saklanması",
}


@dataclass
class Chunk:
    chunk_id: str
    drug_id: str
    section: str
    idx: int
    text: str  # ham metin
    embed_text: str  # embedding'e giren metin (prefix'li olabilir)
    element: str
    drug_name: str


def split_section(text: str, max_chars: int = 1200, overlap_lines: int = 0) -> list[str]:
    lines = [l for l in text.split("\n") if l.strip()]
    chunks, cur, cur_len = [], [], 0
    for ln in lines:
        add = len(ln) + 1
        if cur and cur_len + add > max_chars:
            chunks.append("\n".join(cur))
            cur = cur[-overlap_lines:] if overlap_lines else []
            cur_len = sum(len(x) + 1 for x in cur)
        cur.append(ln)
        cur_len += add
    if cur:
        chunks.append("\n".join(cur))
    # tek satır max_chars'tan uzunsa cümle sınırından kırp
    out = []
    for c in chunks:
        while len(c) > max_chars * 1.5:
            cut = c.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > 0 else max_chars
            out.append(c[:cut].strip())
            c = c[cut:].strip()
        out.append(c)
    return [c for c in out if c.strip()]


def chunk_drugs(
    drugs: list[Drug],
    max_chars: int = 1200,
    overlap_lines: int = 0,
    prefix: bool = False,
    skip_sections: tuple[str, ...] = (),
) -> list[Chunk]:
    out: list[Chunk] = []
    for d in drugs:
        for sec in SECTION_ORDER:
            if sec in skip_sections or sec not in d.sections:
                continue
            for i, t in enumerate(split_section(d.sections[sec], max_chars, overlap_lines)):
                cid = hashlib.md5(f"{d.drug_id}|{sec}|{i}".encode()).hexdigest()[:12]
                et = f"İlaç: {d.drug_name} | Bölüm: {SECTION_LABELS[sec]}\n{t}" if prefix else t
                out.append(Chunk(cid, d.drug_id, sec, i, t, et, d.element, d.drug_name))
    return out
