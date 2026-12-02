#!/usr/bin/env python3
"""
TİTCK Tüm Veri Seti (15.000+ KT) Sürüm Tekilleştirme & Aktif Manifest Üreticisi
- Hiçbir PDF dosyasını diskten silmez.
- Aynı (normalize ilaç adı + etkin madde) ve aynı firma (veya eski kayıtta boş firma)
  olan kayıtlardan en güncel kt_onay_tarihi'ne sahip sürümü 'active', eskilerini 'superseded' işaretler.
- Farklı firmaların aynı isimli jenerik ürünlerine (örn. serumlar) ASLA dokunmaz.
- Çıktı: data/active_kt_manifest.json
"""

import html
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
META_FILE = ROOT / "titck_clean_metadata.json"
PROFIL_FILE = ROOT / "kt_profil_raporu.jsonl"
BATCH_INDEX = ROOT.parent / "data" / "ocr_cleaned" / "batch_index.json"
OUT_MANIFEST = ROOT.parent / "data" / "active_kt_manifest.json"

TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def norm_drug_name(raw: str) -> str:
    s = html.unescape(raw or "").strip()
    s = re.sub(r"\s*[-–(]\s*(?:ÜRET[İI]M\s*YER[İI]|Ü\.?\s*Y\.?|KT\b).*$", "", s, flags=re.IGNORECASE)
    s = s.translate(TR_MAP).upper()
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\.(?=\s|$|[A-Z])", r"\1", s)  # '2.5. MG' -> '2.5 MG'
    s = re.sub(r"[^A-Z0-9.%+/ ]+", " ", s)
    s = re.sub(r"\bFILM\s+KAPLI\b", "FILM", s)
    s = re.sub(r"\bTB\b|\bTAB\b", "TABLET", s)
    s = re.sub(r"(\d)\s+(MG|ML|MCG|G|GR|IU|U|MMOL)\b", r"\1\2", s)
    s = re.sub(r"\b(\d+)\s*%\s*", r"%\1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_element(raw: str) -> str:
    s = html.unescape(raw or "").translate(TR_MAP).upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s).strip()
    return " ".join(sorted(set(s.split())))


def norm_firm_head(raw: str) -> str:
    s = html.unescape(raw or "").translate(TR_MAP).upper()
    toks = re.findall(r"[A-Z0-9]{2,}", s)
    return toks[0] if toks else ""


def parse_date_tuple(val: str) -> tuple:
    val = str(val or "").strip()
    m = re.search(r"(\d{2})[./-](\d{2})[./-](\d{4})", val)
    if m:
        return (int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m2 = re.search(r"(\d{4})[./-](\d{2})[./-](\d{2})", val)
    if m2:
        return (int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
    return (0, 0, 0)


def parse_filename_date(fn: str) -> tuple:
    """Aynı onay tarihli 2 PDF'te dosya adındaki yükleme tarihini (_08_05_2026) kıyaslar."""
    m = re.search(r"(\d{2})_(\d{2})_(20\d{2})", fn)
    if m:
        return (int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return (0, 0, 0)


def main():
    meta_list = json.loads(META_FILE.read_text(encoding="utf-8"))
    profile_by_pdf = {
        json.loads(line)["filename"]: json.loads(line)
        for line in open(PROFIL_FILE, "r", encoding="utf-8")
    }
    batch_index = json.loads(BATCH_INDEX.read_text(encoding="utf-8")) if BATCH_INDEX.exists() else {}

    def is_clean_digital(fn: str) -> bool:
        p = profile_by_pdf.get(fn)
        return bool(p and len(p.get("body_sections_found", [])) == 5 and not p.get("ocr_candidate_pages"))

    # 1. Tüm KT'li kayıtları (normalize_ad, etkin_madde) altında topla
    by_drug = defaultdict(list)
    all_records = {}

    for rec in meta_list:
        fn = rec.get("kt_pdf")
        if not fn or fn not in profile_by_pdf:
            continue
        item = {
            "id": rec.get("id"),
            "kt_pdf": fn,
            "name": html.unescape(rec.get("name", "")).strip(),
            "element": html.unescape(rec.get("element", "")).strip(),
            "firm_name": html.unescape(rec.get("firm_name", "")).strip(),
            "firm_head": norm_firm_head(rec.get("firm_name", "")),
            "kt_onay_tarihi": rec.get("kt_onay_tarihi", ""),
            "date_tuple": parse_date_tuple(rec.get("kt_onay_tarihi", "")),
            "fn_date_tuple": parse_filename_date(fn),
            "is_clean_digital": is_clean_digital(fn),
            "in_ocr_batch": fn in batch_index,
            "ocr_score": batch_index[fn]["avg_w_after"] if fn in batch_index else None,
            "image_only_pages": batch_index[fn].get("image_only_pages", 0) if fn in batch_index else 0,
            "status": "active",
            "superseded_by": None,
            "superseded_reason": None,
        }
        all_records[fn] = item
        key = (norm_drug_name(item["name"]), norm_element(item["element"]))
        by_drug[key].append(item)

    # 2. Grup içi güvenli sürüm elemesi (firma korumalı + boş firma telafili)
    multi_firm_preserved = 0
    for key, recs in by_drug.items():
        if len(recs) < 2:
            continue

        # Firması dolu olanları firmalarına göre ayır, boşları ayrı tut
        by_firm = defaultdict(list)
        empty_firm_recs = []
        for r in recs:
            if r["firm_head"]:
                by_firm[r["firm_head"]].append(r)
            else:
                empty_firm_recs.append(r)

        if len(by_firm) > 1:
            multi_firm_preserved += 1

        # Sıralama kriteri: 1) En yeni onay tarihi, 2) Temiz dijital PDF, 3) Dosya adı tarihi, 4) Yüksek OCR skoru
        def rank_key(x):
            return (
                x["date_tuple"],
                1 if x["is_clean_digital"] else 0,
                x["fn_date_tuple"],
                x["ocr_score"] if x["ocr_score"] is not None else 100.0,
            )

        # Aynı firma içindeki eski sürümleri işaretle
        firm_winners = []
        for f_head, f_recs in by_firm.items():
            f_recs.sort(key=rank_key, reverse=True)
            winner = f_recs[0]
            firm_winners.append(winner)
            for old in f_recs[1:]:
                old["status"] = "superseded"
                old["superseded_by"] = winner["kt_pdf"]
                old["superseded_reason"] = f"same_firm_newer ({old['kt_onay_tarihi']} -> {winner['kt_onay_tarihi']})"

        # Firması boş olan eski kayıtlar (TELORA 80MG 27/08/2012 gibi)
        if empty_firm_recs:
            if len(firm_winners) == 1:
                winner = firm_winners[0]
                for old in empty_firm_recs:
                    if old["date_tuple"] <= winner["date_tuple"]:
                        old["status"] = "superseded"
                        old["superseded_by"] = winner["kt_pdf"]
                        old["superseded_reason"] = f"empty_firm_older ({old['kt_onay_tarihi']} -> {winner['kt_onay_tarihi']})"
            elif len(firm_winners) == 0:
                empty_firm_recs.sort(key=rank_key, reverse=True)
                winner = empty_firm_recs[0]
                for old in empty_firm_recs[1:]:
                    old["status"] = "superseded"
                    old["superseded_by"] = winner["kt_pdf"]
                    old["superseded_reason"] = f"both_empty_firm_newer ({old['kt_onay_tarihi']} -> {winner['kt_onay_tarihi']})"

    # 3. İstatistik raporu
    total_cnt = len(all_records)
    active_all = [r for r in all_records.values() if r["status"] == "active"]
    sup_all = [r for r in all_records.values() if r["status"] == "superseded"]

    sup_digital = [r for r in sup_all if not r["in_ocr_batch"]]
    sup_ocr = [r for r in sup_all if r["in_ocr_batch"]]

    active_ocr = [r for r in active_all if r["in_ocr_batch"]]
    vlm_under_80 = [r for r in active_ocr if r["ocr_score"] is not None and r["ocr_score"] < 80.0]
    vlm_80_90_img = [r for r in active_ocr if r["image_only_pages"] > 0 and r["ocr_score"] is not None and 80.0 <= r["ocr_score"] < 90.0]
    vlm_80_90_emb = [r for r in active_ocr if r["image_only_pages"] == 0 and r["ocr_score"] is not None and 80.0 <= r["ocr_score"] < 90.0]
    ocr_90_95 = [r for r in active_ocr if r["ocr_score"] is not None and 90.0 <= r["ocr_score"] < 95.0]
    ocr_95_plus = [r for r in active_ocr if r["ocr_score"] is not None and r["ocr_score"] >= 95.0]

    print(f"• Kalan AKTİF OCR kümesi                       : {len(active_ocr):,} PDF")
    print(f"    ├─ < %80 (Kesin VLM — ağır/çökmüş)         : {len(vlm_under_80):,} PDF")
    print(f"    ├─ %80-%90 Saf Foto (VLM adayı)            : {len(vlm_80_90_img):,} PDF")
    print(f"    ├─ %80-%90 Gömülü Metin (Metin onarımı)    : {len(vlm_80_90_emb):,} PDF")
    print(f"    ├─ %90-%95 (Ufak rötuş / metin onarımı)    : {len(ocr_90_95):,} PDF")
    print(f"    └─ >= %95 (Örneklem & CECLOR kuralı check) : {len(ocr_95_plus):,} PDF")

    # Doğrulama: METHOTREXAT, PARAFLEX ve TELORA ne olmuş?
    print("\n🔍 ÖRNEK DOĞRULAMA (METHOTREXAT / PARAFLEX / TELORA):")
    for kw in ("METHOTREXAT", "PARAFLEX", "TELORA"):
        hits = [r for r in all_records.values() if kw in norm_drug_name(r["name"])]
        for h in sorted(hits, key=lambda x: (x["name"], x["date_tuple"])):
            st = "✅ AKTİF" if h["status"] == "active" else f"🗑️ ESKİ (-> {h['superseded_by']})"
            kind = "DİJİTAL" if h["is_clean_digital"] else f"OCR({h['ocr_score']}%)"
            print(f"  [{h['kt_onay_tarihi'] or 'tarihsiz':<10}] {kind:<11} | {h['firm_head'] or 'BOŞ':<10} | {h['name'][:38]:<38} | {st}")

    # Manifest'i kaydet (date_tuple JSON'a string/list olarak döner)
    serializable = {}
    for fn, r in all_records.items():
        rec_out = {k: v for k, v in r.items() if k not in ("date_tuple", "fn_date_tuple")}
        serializable[fn] = rec_out
    OUT_MANIFEST.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 Manifest kaydedildi -> {OUT_MANIFEST.resolve()}")


if __name__ == "__main__":
    main()