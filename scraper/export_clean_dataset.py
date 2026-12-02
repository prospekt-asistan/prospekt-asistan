#!/usr/bin/env python3
"""
Onaylı OCR belgelerini ekip için temiz, tek dosya RAG/DB şemasına dönüştürür.
Kullanım:
  python scraper/export_clean_dataset.py
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import docling_ocr as core

OCR_DIR = PROJECT_ROOT / "data" / "ocr_cleaned"
DOCS_DIR = OCR_DIR / "docs"
INDEX_PATH = OCR_DIR / "batch_index.json"
APPROVED_PATH = OCR_DIR / "onaylanan_belgeler.json"
META_PATH = ROOT / "titck_clean_metadata.json"
OUT_PATH = OCR_DIR / "prospekt_clean_v1_sample50.json"

SECTION_KEYS = {
    0: "header",
    1: "1_nedir_ve_ne_icin_kullanilir",
    2: "2_kullanmadan_once_dikkat",
    3: "3_nasil_kullanilir",
    4: "4_olasi_yan_etkiler",
    5: "5_saklanmasi",
}

SEC_PATTERNS = {
    1: re.compile(r"^1\s*(?:[.):\-]\s*|\s+).*?(?:nedir|ne\s+icin|kullanil)"),
    2: re.compile(r"^2\s*(?:[.):\-]\s*|\s+).*?(?:kullanmadan\s+once|kullanilmadan\s+once|kullanimindan\s+once|dikkat\s+edilmesi|dikkatli\s+kullan|oncelikle|bilmeniz)"),
    3: re.compile(r"^3\s*(?:[.):\-]\s*|\s+).*?(?:nasil\s+kullan|nasil\s+uygula|nasil\s+veril|kullanimi)"),
    4: re.compile(r"^4\s*(?:[.):\-]\s*|\s+).*?(?:yan\s+etki|istenmeyen\s+etki)"),
    5: re.compile(r"^5\s*(?:[.):\-]\s*|\s+).*?(?:saklan|saklama|muhafaza)"),
}


def split_titck_sections(all_lines: List[str]) -> Dict[str, str]:
    # 1) Aday başlıkları bul
    candidates: List[tuple[int, int]] = []
    for i, ln in enumerate(all_lines):
        clean_sk = core.ascii_skeleton(re.sub(r"^[\s#*•\-–—]+", "", ln))
        for sec_no, pat in SEC_PATTERNS.items():
            if pat.match(clean_sk):
                candidates.append((i, sec_no))
                break

    # 2) İçindekiler bloğunu (TOC) ayır
    toc_lines = set()
    run: List[tuple[int, int]] = []
    for cand in candidates:
        if not run:
            run = [cand]
        elif cand[1] > run[-1][1] and (cand[0] - run[-1][0]) <= 4:
            run.append(cand)
        else:
            if len(run) >= 3 and run[0][0] < max(40, len(all_lines) // 2):
                toc_lines.update(x[0] for x in run)
            run = [cand]
    if len(run) >= 3 and run[0][0] < max(40, len(all_lines) // 2):
        toc_lines.update(x[0] for x in run)

    # 3) Gerçek bölüm başlıklarına göre böl (bahsettiğim döngü burası)
    real_heads = {i: sec_no for i, sec_no in candidates if i not in toc_lines}
    buckets: Dict[int, List[str]] = {k: [] for k in SECTION_KEYS}
    cur_sec = 0
    for i, ln in enumerate(all_lines):
        if i in real_heads and real_heads[i] > cur_sec:
            cur_sec = real_heads[i]
        elif cur_sec == 4:
            clean_sk = core.ascii_skeleton(re.sub(r"^[\s#*•\-–—]+", "", ln))
            if (len(clean_sk) <= 65 and re.search(r"saklanmas\w*\b", clean_sk)) or (
                "cocuklarin goremeyecegi" in clean_sk
            ):
                cur_sec = 5
        buckets[cur_sec].append(ln)

    return {SECTION_KEYS[k]: "\n".join(v).strip() for k, v in buckets.items()}

def load_metadata_map() -> Dict[str, dict]:
    if not META_PATH.exists():
        return {}
    rows = json.loads(META_PATH.read_text(encoding="utf-8"))
    return {r["kt_pdf"]: r for r in rows if isinstance(r, dict) and r.get("kt_pdf")}


def main() -> None:
    approved = sorted(json.loads(APPROVED_PATH.read_text(encoding="utf-8")))
    batch_idx = json.loads(INDEX_PATH.read_text(encoding="utf-8")) if INDEX_PATH.exists() else {}
    meta_map = load_metadata_map()

    drugs = []
    sec_hits = {k: 0 for k in SECTION_KEYS.values()}

    for fn in approved:
        dp = DOCS_DIR / f"{Path(fn).stem}.json"
        if not dp.exists():
            continue
        doc = json.loads(dp.read_text(encoding="utf-8"))
        meta = meta_map.get(fn, {})
        idx_rec = batch_idx.get(fn, {})

        pages_clean = []
        all_lines: List[str] = []
        for pno in sorted(doc.get("pages", {}).keys(), key=lambda x: int(x)):
            lines = [ln.strip() for ln in doc["pages"][pno].get("after_lines", []) if ln.strip()]
            if not lines:
                continue
            pages_clean.append({"page_number": int(pno), "text": "\n".join(lines)})
            all_lines.extend(lines)

        sections = split_titck_sections(all_lines)
        for k, val in sections.items():
            if val:
                sec_hits[k] += 1

        has_tables = any(ln.startswith("|") and ln.count("|") >= 2 for ln in all_lines)

        drugs.append({
            "drug_id": Path(fn).stem,
            "pdf_filename": fn,
            "drug_name": doc.get("drug_name", idx_rec.get("drug_name", fn)),
            "brand": doc.get("brand_upper", ""),
            "active_ingredient": meta.get("active_ingredient") or meta.get("etkin_madde") or "",
            "firm": meta.get("firm") or meta.get("firma") or meta.get("company") or "",
            "page_count": len(pages_clean),
            "has_tables": has_tables,
            "ocr_engine": doc.get("ocr_engine", ""),
            "verified": True,
            "sections": sections,
            "pages": pages_clean,
            "full_text": "\n".join(all_lines),
        })

    payload = {
        "schema_version": "1.0",
        "dataset_stage": "group1_verified_sample",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "drug_count": len(drugs),
        "drugs": drugs,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"HAZIR: {OUT_PATH} ({len(drugs)} ilac, {size_kb:.0f} KB)")
    print("Bolum yakalama oranlari:", sec_hits)
    print("Eksik bolumlu:", [d["drug_name"][:32] for d in drugs if any(not v for k, v in d["sections"].items() if k != "header")])

if __name__ == "__main__":
    main()