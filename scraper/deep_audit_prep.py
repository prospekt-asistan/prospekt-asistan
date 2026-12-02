#!/usr/bin/env python3
"""
OCR Fazı Derin Denetim Hazırlığı:
1) Yarım kalan zip ayıklamasından etkilenmiş mi kontrol eder, batch_index.json'ı aktif manifestle eşitler.
2) TÜM 15.178 aktif PDF'te sıkı 'Resmi Üst Yazı / Zombi' ve 'KÜB (KT yerine yüklenen)' taraması yapar.
3) 56 VLM PDF'inde Markdown/halüsinasyon artığı (![...], .png, ```) tarar.
4) Gerçekte <%90 olan gömülü metin PDF'lerini Tip-A (Türkçe harf bölünmesi) vs Tip-B (bozuk CMap/çöp) diye ayırır.
5) Her kalite bandından orantılı rastgele denetim örneklemi (%10 = ~200 PDF, öncelikli ilk 40'ı ekrana basar) üretir.
"""

from __future__ import annotations

import json
import pickle
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import docling_ocr as core

KT_DIR = ROOT.parent / "data" / "kt"
MANIFEST_PATH = ROOT.parent / "data" / "active_kt_manifest.json"
PROFIL_PATH = ROOT / "kt_profil_raporu.jsonl"
OCR_DIR = ROOT.parent / "data" / "ocr_cleaned"
DOCS_DIR = OCR_DIR / "docs"
INDEX_PATH = OCR_DIR / "batch_index.json"
LM_CACHE_PATH = OCR_DIR / "_lm_cache.pkl"
AUDIT_OUT = OCR_DIR / "audit_sample_10pct.json"

RE_ZOMBIE_STRICT = re.compile(
    r"hizmete\s+ozel|ruhsatname\s+gonderimi|belge\s+dogrulama\s+kodu|kep\s+adresi|kurum\s+baskani|ilgi\s*[:;]",
    re.IGNORECASE,
)
RE_KUB_HEADER = re.compile(r"kisa\s+urun\s+bilgisi|farmakodinamik\s+ozellikler|farmakokinetik\s+ozellikler", re.IGNORECASE)
RE_VLM_ARTIFACT = re.compile(r"!\[.*?\]\(.*?\)|\b\w+\.(?:png|jpg|jpeg)\b|```", re.IGNORECASE)
RE_TR_SPLIT_TOKENS = {"nce", "ba", "nda", "saklay", "akci", "karaci", "unuz", "una", "mesi", "igin", "ilag", "gekilde", "mati", "matini"}


def meta_skeletons(name: str, element: str) -> set[str]:
    toks = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}", f"{name} {element}")
    return {core.ascii_skeleton(t) for t in toks}


def true_quality_v2(doc_data: dict, engine: core.UnifiedMedicalOcrEngine, meta_skels: set[str]):
    all_lines = []
    for p in doc_data.get("pages", {}).values():
        all_lines.extend(p.get("after_lines", []))
    words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}", " ".join(all_lines))
    if not words:
        return 0.0, Counter(), all_lines

    valid = 0
    unknowns = Counter()
    for w in words:
        wl = core.tr_lower(w)
        if core.ascii_skeleton(w) in meta_skels or engine.is_morphologically_valid(wl):
            valid += 1
        elif wl in ("in", "ın", "un", "ün", "nin", "nın", "nun", "nün", "den", "dan", "ten", "tan", "ye", "ya", "yi", "yı", "yu", "yü"):
            valid += 1
        else:
            unknowns[w] += 1
    return round((valid / len(words)) * 100.0, 1), unknowns, all_lines


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    profile_by_pdf = {
        json.loads(line)["filename"]: json.loads(line)
        for line in open(PROFIL_PATH, "r", encoding="utf-8")
    }
    index_data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    with open(LM_CACHE_PATH, "rb") as f:
        engine = pickle.load(f)

    # 1) batch_index.json bütünlük kontrolü (yarım zip ayıklaması hasarı var mı?)
    active_ocr_set = {fn for fn, info in manifest.items() if info.get("status") == "active" and info.get("in_ocr_batch")}
    extra_in_index = [fn for fn in index_data if fn not in active_ocr_set]
    vlm_in_index = sum(1 for fn, it in index_data.items() if fn in active_ocr_set and str(it.get("ocr_engine", "")).startswith("Qwen2.5-VL"))

    # Aktif JSON'larda eski 'ÜRETİM YERİ' başlık bug'ı geri gelmiş mi kontrol et
    uretim_yeri_reverted = 0
    for fn in active_ocr_set:
        dp = DOCS_DIR / f"{Path(fn).stem}.json"
        if not dp.exists():
            continue
        txt = dp.read_text(encoding="utf-8")
        if re.search(r'"[1-5]\.\s+[^"]{0,120}ÜRET[İI]M\s*YER[İI]', txt, flags=re.IGNORECASE):
            uretim_yeri_reverted += 1

    print("=" * 88)
    print("🩺 1) DOSYA BÜTÜNLÜK KONTROLÜ (Yarım Zip Ayıklama Testi)")
    print("=" * 88)
    print(f"• batch_index.json toplam kayıt       : {len(index_data)} (olması gereken aktif: {len(active_ocr_set)})")
    print(f"• İndekste kalmış eski/superseded     : {len(extra_in_index)}")
    print(f"• Aktif VLM (Qwen2.5-VL) kayıt sayısı : {vlm_in_index}")
    print(f"• Eski 'ÜRETİM YERİ' geri dönen JSON  : {uretim_yeri_reverted}")

    # 2) TÜM 15.178 AKTİF PDF'TE SIKI ZOMBİ (ÜST YAZI) & KÜB TARAMASI
    zombies = []
    kub_uploads = []
    for fn, info in manifest.items():
        if info.get("status") != "active":
            continue
        prof = profile_by_pdf.get(fn, {})
        sec_cnt = len(prof.get("body_sections_found", []))
        pg_cnt = prof.get("page_count", 0) or prof.get("num_pages", 0)

        # Resmi üst yazı adayları (<=3 sayfa veya <4 bölüm) VEYA uzun KÜB adayları (>=14 sayfa veya <5 bölüm)
        if sec_cnt < 5 or (pg_cnt and (pg_cnt <= 3 or pg_cnt >= 14)):
            p = KT_DIR / fn
            if not p.exists():
                continue
            try:
                with pymupdf.open(p) as pdf:
                    n_pages = len(pdf)
                    p1_txt = pdf[0].get_text("text")
                    p_last = pdf[-1].get_text("text") if n_pages > 1 else ""
                if len(p1_txt.strip()) < 40 and fn in index_data:
                    dp = DOCS_DIR / f"{Path(fn).stem}.json"
                    if dp.exists():
                        d = json.loads(dp.read_text(encoding="utf-8"))
                        p1_txt = "\n".join(d.get("pages", {}).get("1", {}).get("after_lines", []))

                skel1 = core.ascii_skeleton(p1_txt)
                # Gerçek KT'de 1. sayfada 'nedir ve ne icin' veya 'etkin madde' olur; resmi yazıda olmaz!
                has_real_kt_body = ("nedir ve ne icin" in skel1) or ("etkin madde" in skel1)
                if RE_ZOMBIE_STRICT.search(skel1) and not has_real_kt_body:
                    zombies.append((n_pages, info["name"], fn))
                elif RE_KUB_HEADER.search(skel1) and not has_real_kt_body:
                    kub_uploads.append((n_pages, info["name"], fn))
            except Exception:
                pass

    print("\n" + "=" * 88)
    print(f"🚨 2) SIKI TARAMA — KT OLMAYAN RESMİ ÜST YAZILAR: {len(zombies)} | KT YUVASINDA KÜB: {len(kub_uploads)}")
    print("=" * 88)
    for z in zombies:
        print(f"  [ZOMBİ S:{z[0]:>2}] {z[1][:50]:<50} | {z[2]}")
    for k in kub_uploads[:20]:
        print(f"  [KÜB   S:{k[0]:>2}] {k[1][:50]:<50} | {k[2]}")

    # 3) VLM MARKDOWN / HALÜSİNASYON ARTIĞI TARAMASI + YENİ GERÇEK SKORLAR (İ/I DÜZELTMELİ)
    vlm_artifacts = []
    vlm_real_scores = []
    emb_type_a, emb_type_b = [], []
    bands = {"vlm": [], "emb_under_90": [], "emb_90_95": [], "emb_95_plus": []}

    for fn in active_ocr_set:
        dp = DOCS_DIR / f"{Path(fn).stem}.json"
        if not dp.exists():
            continue
        d = json.loads(dp.read_text(encoding="utf-8"))
        m_info = manifest[fn]
        is_vlm = str(d.get("ocr_engine", "")).startswith("Qwen2.5-VL")
        tq, unks, all_lines = true_quality_v2(d, engine, meta_skeletons(m_info["name"], m_info.get("element", "")))

        if is_vlm:
            bands["vlm"].append((tq, fn, m_info["name"]))
            vlm_real_scores.append((tq, len(d.get("pages", {})), m_info["name"], fn, unks.most_common(5)))
            for pno, pinfo in d.get("pages", {}).items():
                for ln in pinfo.get("after_lines", []):
                    if RE_VLM_ARTIFACT.search(ln):
                        vlm_artifacts.append((m_info["name"], fn, pno, ln[:110]))
        else:
            if tq < 90.0:
                bands["emb_under_90"].append((tq, fn, m_info["name"]))
                # Tip A (Türkçe harf bölünmesi) vs Tip B (Bozuk font/CMap: büyük harf çöp tokenlar)
                unk_low = {core.ascii_skeleton(k): v for k, v in unks.items()}
                split_hits = sum(unk_low.get(tok, 0) for tok in RE_TR_SPLIT_TOKENS)
                garble_hits = sum(v for k, v in unks.items() if k.isupper() and len(k) >= 4 and not any(c in k for c in "AEIOUİÖÜ") or len(re.findall(r"[BCDFGHJKLMNPRSTVWXYZ]{4,}", k)) > 0)
                entry = (tq, len(d.get("pages", {})), m_info["name"], fn, unks.most_common(5))
                if garble_hits >= 5 and split_hits < garble_hits:
                    emb_type_b.append(entry)
                else:
                    emb_type_a.append(entry)
            elif tq < 95.0:
                bands["emb_90_95"].append((tq, fn, m_info["name"]))
            else:
                bands["emb_95_plus"].append((tq, fn, m_info["name"]))

    print("\n" + "=" * 88)
    print(f"🧹 3) VLM MARKDOWN/RESİM ARTIĞI TARAMASI (56 PDF): {len(vlm_artifacts)} satır")
    print("=" * 88)
    for a in vlm_artifacts[:15]:
        print(f"  {a[0][:30]:<30} (S.{a[2]}) | {a[3]}")

    vlm_real_scores.sort(key=lambda x: x[0])
    print(f"\n   VLM Gerçek Skor (<%93 kalanlar — İ/I düzeltmeli):")
    for tq, pg, name, fn, u in vlm_real_scores:
        if tq < 93.0:
            print(f"   %{tq:>5.1f} | S:{pg:>2} | {name[:30]:<30} | {', '.join(f'{w}({c})' for w,c in u)}")

    print("\n" + "=" * 88)
    print("📊 4) AKTİF 2.077 OCR GERÇEK BANT DAĞILIMI (İ/I DÜZELTMELİ)")
    print("=" * 88)
    print(f"  • VLM (Qwen2.5-VL)                  : {len(bands['vlm']):>4} PDF")
    print(f"  • Gömülü >= %95                     : {len(bands['emb_95_plus']):>4} PDF")
    print(f"  • Gömülü %90 - %95                  : {len(bands['emb_90_95']):>4} PDF")
    print(f"  • Gömülü < %90 (Toplam)             : {len(bands['emb_under_90']):>4} PDF")
    print(f"      ├─ Tip-A (Türkçe harf bölünme)  : {len(emb_type_a):>4} PDF")
    print(f"      └─ Tip-B (Bozuk font/CMap çöp)  : {len(emb_type_b):>4} PDF")
    if emb_type_b:
        print("   Tip-B Örnekleri (İlk 10):")
        for tq, pg, name, fn, u in sorted(emb_type_b)[:10]:
            print(f"      %{tq:>5.1f} | S:{pg:>2} | {name[:30]:<30} | {', '.join(f'{w}({c})' for w,c in u)}")

    # 5) KATMANLI %10 RASTGELE DENETİM ÖRNEKLEMİ (~208 PDF, ilk 30 öncelikli link)
    random.seed(2026)
    audit_sample = {}
    for b_name, pool in bands.items():
        k = max(5, round(len(pool) * 0.10))
        chosen = random.sample(pool, min(k, len(pool)))
        audit_sample[b_name] = [
            {"true_q": tq, "filename": fn, "drug_name": nm, "url": f"http://localhost:8766/doc/{fn}"}
            for tq, fn, nm in sorted(chosen, key=lambda x: x[0])
        ]
    AUDIT_OUT.write_text(json.dumps(audit_sample, ensure_ascii=False, indent=2), encoding="utf-8")
    total_s = sum(len(v) for v in audit_sample.values())
    print("\n" + "=" * 88)
    print(f"🎯 5) KATMANLI %10 DENETİM ÖRNEKLEMİ KAYDEDİLDİ: {total_s} PDF -> {AUDIT_OUT.name}")
    print("=" * 88)
    for b_name, rows in audit_sample.items():
        print(f"  [{b_name}] ({len(rows)} seçildi — ilk 3):")
        for r in rows[:3]:
            print(f"     %{r['true_q']:>5.1f} | {r['drug_name'][:32]:<32} | {r['url']}")


if __name__ == "__main__":
    main()