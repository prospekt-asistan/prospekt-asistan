#!/usr/bin/env python3
"""
Aktif 2.077 OCR Belgesini EasyOCR'ı Tekrar Çalıştırmadan Yeniden Onarma,
>=%95 Dahil Anomali Taraması ve Colab L4 VLM Paketi Hazırlama Scripti
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import docling_ocr as core
import batch_ocr_runner as runner

META_FILE = ROOT / "titck_clean_metadata.json"
PROFIL_FILE = ROOT / "kt_profil_raporu.jsonl"
MANIFEST_FILE = ROOT.parent / "data" / "active_kt_manifest.json"
KT_DIR = ROOT.parent / "data" / "kt"

OCR_DIR = ROOT.parent / "data" / "ocr_cleaned"
DOCS_DIR = OCR_DIR / "docs"
INDEX_PATH = OCR_DIR / "batch_index.json"
BACKUP_INDEX_PATH = OCR_DIR / "batch_index_backup.json"
VLM_TARGETS_JSON = OCR_DIR / "vlm_targets.json"
VLM_ZIP_PATH = OCR_DIR / "vlm_pdfs.zip"


def merge_split_heading_lines(lines: List[str], warnings: List[str], traces: List[list]):
    """Önceki koşuda 2 satıra bölünmüş ('1. CECLOR nedir ve ne için kullan' + 'ılır?') başlıklarını birleştirir."""
    out_l, out_w, out_t = [], [], []
    skip = False
    for i, txt in enumerate(lines):
        if skip:
            skip = False
            continue
        w = warnings[i] if i < len(warnings) else ""
        tr = traces[i] if i < len(traces) else []
        if re.match(r"^\s*[1-5]\s*[.,)\-].+kullan\s*$", txt, flags=re.IGNORECASE) and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if re.fullmatch(r"[ıi1l]l[ıi1l]r\??", nxt, flags=re.IGNORECASE):
                out_l.append(f"{txt.rstrip()}{nxt}")
                out_w.append(w)
                out_t.append(tr)
                skip = True
                continue
        out_l.append(txt)
        out_w.append(w)
        out_t.append(tr)
    return out_l, out_w, out_t


def ensure_clean_lm(profile_rows: List[dict]) -> core.UnifiedMedicalOcrEngine:
    """Kesme ekli eski _lm_cache.pkl varsa otomatik silip temiz sözlükle 28 sn'de yeniden üretir."""
    engine = runner.load_or_train_engine(profile_rows)
    if engine.word_freq.get("ınız", 0) > 5 or engine.word_freq.get("ın", 0) > 5:
        print("♻️ Eski önbellekte kesme-eki kirliliği ('ın'/'ınız') tespit edildi -> Temiz sözlük yeniden kuruluyor...")
        for p in (runner.LM_CACHE_PATH, ROOT / "_lm_cache.pkl"):
            if p.exists():
                p.unlink()
        engine = runner.load_or_train_engine(profile_rows)
    return engine


def main():
    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    meta_by_pdf = {r["kt_pdf"]: r for r in json.loads(META_FILE.read_text(encoding="utf-8")) if r.get("kt_pdf")}
    profile_rows = [json.loads(line) for line in open(PROFIL_FILE, "r", encoding="utf-8")]

    if INDEX_PATH.exists() and not BACKUP_INDEX_PATH.exists():
        shutil.copy2(INDEX_PATH, BACKUP_INDEX_PATH)

    old_index = json.loads(INDEX_PATH.read_text(encoding="utf-8")) if INDEX_PATH.exists() else {}
    saved_overrides = (
        json.loads(core.OVERRIDES_JSON_PATH.read_text(encoding="utf-8"))
        if core.OVERRIDES_JSON_PATH.exists()
        else {}
    )

    engine = ensure_clean_lm(profile_rows)

    active_ocr_fns = [
        fn for fn, info in manifest.items()
        if info.get("status") == "active" and info.get("in_ocr_batch")
    ]
    print(f"\n🔄 {len(active_ocr_fns):,} aktif OCR belgesi temiz kurallarla yeniden onarılıyor (EasyOCR kapalı)...")

    new_index: Dict[str, dict] = {}
    anomalies = {"uretim_yeri_head": [], "ml_to_mi": [], "score_dropped": []}

    for idx, fn in enumerate(active_ocr_fns, 1):
        doc_path = DOCS_DIR / f"{Path(fn).stem}.json"
        if not doc_path.exists():
            continue

        doc_data = json.loads(doc_path.read_text(encoding="utf-8"))
        meta_rec = meta_by_pdf.get(fn, {"name": doc_data.get("drug_name", fn)})
        brand_upper, display_name = runner.infer_brand_and_title(meta_rec, fn)

        doc_data["drug_name"] = display_name
        doc_data["brand_upper"] = brand_upper
        ambiguous_queue: List[core.AmbiguousTokenItem] = []

        w_before_list, w_after_list = [], []
        total_warnings, total_a, total_b = 0, 0, 0

        for pno_str, p_info in doc_data.get("pages", {}).items():
            pno = int(pno_str)
            raw_before = p_info.get("before_lines", [])
            raw_warn = p_info.get("visual_warnings", [""] * len(raw_before))
            raw_trace = p_info.get("line_traces", [[] for _ in raw_before])

            before_lines, warnings, traces = merge_split_heading_lines(raw_before, raw_warn, raw_trace)

            repaired_raw = [
                core.repair_full_line(
                    txt,
                    l_idx,
                    pno,
                    fn,
                    brand_upper,
                    brand_upper,
                    engine,
                    ambiguous_queue,
                    prev_line=(before_lines[l_idx - 1] if l_idx > 0 else ""),
                )
                for l_idx, txt in enumerate(before_lines)
            ]
            after_lines = core.normalize_list_bullets_on_page(repaired_raw)

            for l_i in range(len(after_lines)):
                ov_val = saved_overrides.get(f"{fn}::{pno}::{l_i}")
                if isinstance(ov_val, dict) and ov_val.get("orig") == before_lines[l_i]:
                    after_lines[l_i] = ov_val["text"]

            wb, cb = core.compute_estimated_quality(before_lines, engine, brand_upper)
            wa, ca = core.compute_estimated_quality(after_lines, engine, brand_upper)
            rep_c = sum(1 for b, a in zip(before_lines, after_lines) if b != a)

            p_info["before_lines"] = before_lines
            p_info["after_lines"] = after_lines
            p_info["visual_warnings"] = warnings
            p_info["line_traces"] = traces
            p_info["w_qual_before"] = round(wb, 1)
            p_info["w_qual_after"] = round(wa, 1)
            p_info["c_qual_before"] = round(cb, 1)
            p_info["c_qual_after"] = round(ca, 1)
            p_info["repaired_lines"] = rep_c

            w_before_list.append(wb)
            w_after_list.append(wa)
            total_warnings += sum(1 for w in warnings if w)
            total_a += p_info.get("path_a_hits", 0)
            total_b += p_info.get("path_b_hits", 0)

            # Otomatik anomali taraması (tüm gruplar, >=%95 dahil!)
            page_joined = "\n".join(after_lines)
            if re.search(r"^[1-5]\.\s+.*ÜRET[İI]M\s*YER[İI]", page_joined, flags=re.IGNORECASE | re.MULTILINE):
                anomalies["uretim_yeri_head"].append(f"{display_name} ({fn} S.{pno})")
            if re.search(r"\b\d+(?:[.,]\d+)?\s*mi\b", page_joined):
                anomalies["ml_to_mi"].append(f"{display_name} ({fn} S.{pno})")

        doc_data["ambiguous_items"] = [asdict(x) for x in ambiguous_queue]
        doc_path.write_text(json.dumps(doc_data, ensure_ascii=False, indent=2), encoding="utf-8")

        avg_wb = round(sum(w_before_list) / max(len(w_before_list), 1), 1)
        avg_wa = round(sum(w_after_list) / max(len(w_after_list), 1), 1)
        old_meta = old_index.get(fn, {})

        if avg_wa < avg_wb - 0.5:
            anomalies["score_dropped"].append((round(avg_wa - avg_wb, 1), display_name, fn, avg_wb, avg_wa))

        new_index[fn] = {
            "filename": fn,
            "drug_name": display_name,
            "category": doc_data.get("category", old_meta.get("category", "dirty_embedded_ocr")),
            "page_count": len(doc_data.get("pages", {})),
            "image_only_pages": old_meta.get("image_only_pages", 0),
            "avg_w_before": avg_wb,
            "avg_w_after": avg_wa,
            "path_a_hits": total_a,
            "path_b_hits": total_b,
            "warning_count": total_warnings,
            "ambiguous_count": len(ambiguous_queue),
        }

        if idx % 400 == 0 or idx == len(active_ocr_fns):
            print(f"   [{idx:>4}/{len(active_ocr_fns)}] tamamlandı ({time.perf_counter()-t0:.1f} sn)")

    INDEX_PATH.write_text(json.dumps(new_index, ensure_ascii=False, indent=2), encoding="utf-8")

    # Yeni kalite dağılımı + VLM hedef seçimi
    items = list(new_index.values())
    b_95 = sum(1 for x in items if x["avg_w_after"] >= 95.0)
    b_90 = sum(1 for x in items if 90.0 <= x["avg_w_after"] < 95.0)
    b_80_emb = sum(1 for x in items if x["image_only_pages"] == 0 and 80.0 <= x["avg_w_after"] < 90.0)
    vlm_under_80 = [x for x in items if x["avg_w_after"] < 80.0]
    vlm_80_90_img = [x for x in items if x["image_only_pages"] > 0 and 80.0 <= x["avg_w_after"] < 90.0]
    vlm_targets = sorted(vlm_under_80 + vlm_80_90_img, key=lambda x: x["avg_w_after"])

    # Colab L4 için sadece bu küçük VLM hedef listesini paketle
    VLM_TARGETS_JSON.write_text(json.dumps(vlm_targets, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(VLM_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for it in vlm_targets:
            p = KT_DIR / it["filename"]
            if p.exists():
                zf.write(p, arcname=it["filename"])
    zip_mb = VLM_ZIP_PATH.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 86)
    print(f"✅ YENİDEN ONARIM BİTTİ ({time.perf_counter()-t0:.1f} sn) — AKTİF OCR: {len(items):,} PDF")
    print("=" * 86)
    print(f"  >= %95 (Temiz)                   : {b_95:>4} PDF")
    print(f"  %90 - %95                        : {b_90:>4} PDF")
    print(f"  %80 - %90 Gömülü Metin           : {b_80_emb:>4} PDF")
    print(f"  < %80 (Kesin VLM)                : {len(vlm_under_80):>4} PDF")
    print(f"  %80 - %90 Saf Foto (VLM Adayı)   : {len(vlm_80_90_img):>4} PDF")
    print("-" * 86)
    print(f"🛡️ ANOMALİ TARAMASI (TÜM {len(items)} AKTİF PDF — >=%95 DAHİL):")
    print(f"  • Başlıkta 'ÜRETİM YERİ' kalan   : {len(anomalies['uretim_yeri_head'])}")
    print(f"  • '5 mi' birim hatası kalan      : {len(anomalies['ml_to_mi'])}")
    print(f"  • Skoru düşen (wa < wb - 0.5)    : {len(anomalies['score_dropped'])} (eskiden 39 idi)")
    for row in sorted(anomalies["score_dropped"])[:8]:
        print("     ", row)
    print("-" * 86)
    print(f"📦 COLAB L4 VLM PAKETİ HAZIR: {len(vlm_targets)} PDF -> {VLM_ZIP_PATH.name} ({zip_mb:.1f} MB)")
    print("=" * 86)

    # CECLOR & ALEXAN hızlı doğrulama
    for check_fn, label in [("ca8f4db198626.pdf", "CECLOR"), ("c8dbeff558555.pdf", "ALEXAN")]:
        dp = DOCS_DIR / f"{Path(check_fn).stem}.json"
        if dp.exists():
            d = json.loads(dp.read_text(encoding="utf-8"))
            p1 = d["pages"].get("1", {})
            print(f"\n🔍 {label} Sayfa 1 Doğrulama (%{p1.get('w_qual_before')} -> %{p1.get('w_qual_after')}):")
            for ln in p1.get("after_lines", []):
                if any(k in ln for k in ("1.", "2.", "5.", "ml", "mi ", "eczac", "kullanmay")):
                    print("  ", ln)


if __name__ == "__main__":
    main()