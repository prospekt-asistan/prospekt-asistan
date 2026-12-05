#!/usr/bin/env python3
"""
TİTCK Toplu OCR Onarım & Gerçek Denetim Paneli (Lokal + Google Colab GPU Uyumlu)
Kullanım:
  python scraper/batch_ocr_runner.py --quarantine-non-kt   # 16 KÜB -> data/kub/, 2 üst yazı -> data/zombi_ust_yazi/
  python scraper/batch_ocr_runner.py --ui-only             # Filtreli + Onay takipli Denetim Panelini aç
"""

from __future__ import annotations

import argparse
import gc
import html
import json
import pickle
import re
import shutil
import sys
import threading
import time
import urllib.parse
import webbrowser
import zipfile
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import docling_ocr as core

META_FILE = ROOT / "titck_clean_metadata.json"
PROFIL_FILE = ROOT / "kt_profil_raporu.jsonl"
MANIFEST_FILE = ROOT.parent / "data" / "active_kt_manifest.json"
KT_DIR = ROOT.parent / "data" / "kt"
KUB_DIR = ROOT.parent / "data" / "kub"
ZOMBIE_DIR = ROOT.parent / "data" / "zombi_ust_yazi"

BATCH_OUT_DIR = ROOT.parent / "data" / "ocr_cleaned"
DOCS_DIR = BATCH_OUT_DIR / "docs"
QUARANTINE_DOCS_DIR = BATCH_OUT_DIR / "quarantine_docs"
INDEX_JSON_PATH = BATCH_OUT_DIR / "batch_index.json"
LM_CACHE_PATH = BATCH_OUT_DIR / "_lm_cache.pkl"
APPROVED_JSON_PATH = BATCH_OUT_DIR / "onaylanan_belgeler.json"

BATCH_PORT = 8766

# KT yuvasına yanlışlıkla yüklenen 16 KÜB ve 2 resmi üst yazı
KUB_IN_KT_FILES = {
    "Colewinde50.000OnaylKT_01_08_2025.pdf",
    "Lymunir25OnaylKB_1be6934f-0c31-430a-8bef-f71137be84dd.pdf",
    "jy4gOE6pAoKnVv.pdf",
    "f43f1b6d95486.pdf",
    "45aa84fb25948.pdf",
    "7c205aab16593.pdf",
    "ac402ea343384.pdf",
    "2244a19829783.pdf",
    "a28b277e86130.pdf",
    "28db9b4f77535.pdf",
    "375ba09493838.pdf",
    "82bec5ee31230.pdf",
    "17828e3782276.pdf",
    "459fe11896406.pdf",
    "117a784676813.pdf",
    "6cc9ac0663002.pdf",
}

ZOMBIE_LETTER_FILES = {
    "ktwarsu5_8304c0c5-b616-4094-a1b7-3eddcf67f9f4.pdf",  # WARSU (1 sayfa üst yazı)
    "100_10_07_2026.pdf",                                 # TEMOTU (1 sayfa üst yazı)
}


def configure_paths(kt_dir_arg: str, out_dir_arg: str) -> None:
    global KT_DIR, BATCH_OUT_DIR, DOCS_DIR, QUARANTINE_DOCS_DIR, INDEX_JSON_PATH, LM_CACHE_PATH, APPROVED_JSON_PATH
    if kt_dir_arg:
        KT_DIR = Path(kt_dir_arg).resolve()
    if out_dir_arg:
        BATCH_OUT_DIR = Path(out_dir_arg).resolve()
        DOCS_DIR = BATCH_OUT_DIR / "docs"
        QUARANTINE_DOCS_DIR = BATCH_OUT_DIR / "quarantine_docs"
        INDEX_JSON_PATH = BATCH_OUT_DIR / "batch_index.json"
        LM_CACHE_PATH = BATCH_OUT_DIR / "_lm_cache.pkl"
        APPROVED_JSON_PATH = BATCH_OUT_DIR / "onaylanan_belgeler.json"
        core.ADMIN_DICT_PATH = BATCH_OUT_DIR / "admin_sozluk.json"
        core.OVERRIDES_JSON_PATH = BATCH_OUT_DIR / "belge_duzeltmeleri.json"
    
    core.ADMIN_DICT_PATH = BATCH_OUT_DIR / "admin_sozluk.json"
    core.OVERRIDES_JSON_PATH = BATCH_OUT_DIR / "belge_duzeltmeleri.json"

def quarantine_non_kt_documents() -> None:
    """16 KÜB'ü data/kub/, 2 resmi üst yazıyı data/zombi_ust_yazi/ klasörüne taşır ve tüm indekslerden düşer."""
    KUB_DIR.mkdir(parents=True, exist_ok=True)
    ZOMBIE_DIR.mkdir(parents=True, exist_ok=True)
    QUARANTINE_DOCS_DIR.mkdir(parents=True, exist_ok=True)

    all_non_kt = KUB_IN_KT_FILES | ZOMBIE_LETTER_FILES
    moved_kub, moved_zmb, moved_json = 0, 0, 0

    for fn in sorted(all_non_kt):
        src_pdf = KT_DIR / fn
        is_kub = fn in KUB_IN_KT_FILES
        dest_dir = KUB_DIR if is_kub else ZOMBIE_DIR
        if src_pdf.exists():
            dest_pdf = dest_dir / fn
            if dest_pdf.exists():
                dest_pdf = dest_dir / f"from_kt_{fn}"
            shutil.move(str(src_pdf), str(dest_pdf))
            if is_kub:
                moved_kub += 1
            else:
                moved_zmb += 1

        src_json = DOCS_DIR / f"{Path(fn).stem}.json"
        if src_json.exists():
            shutil.move(str(src_json), str(QUARANTINE_DOCS_DIR / src_json.name))
            moved_json += 1

    idx_removed = 0
    if INDEX_JSON_PATH.exists():
        idx = json.loads(INDEX_JSON_PATH.read_text(encoding="utf-8"))
        for fn in all_non_kt:
            if fn in idx:
                del idx[fn]
                idx_removed += 1
        INDEX_JSON_PATH.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")

    if MANIFEST_FILE.exists():
        man = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        for fn in all_non_kt:
            if fn in man:
                man[fn]["status"] = "moved_to_kub" if fn in KUB_IN_KT_FILES else "quarantined_official_letter"
        MANIFEST_FILE.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    r2_targets_path = BATCH_OUT_DIR / "vlm_round2_targets.json"
    r2_zip_path = BATCH_OUT_DIR / "vlm_round2_pdfs.zip"
    r2_removed = 0
    if r2_targets_path.exists():
        r2_list = json.loads(r2_targets_path.read_text(encoding="utf-8"))
        new_r2 = [it for it in r2_list if it.get("filename") not in all_non_kt]
        r2_removed = len(r2_list) - len(new_r2)
        if r2_removed > 0:
            r2_targets_path.write_text(json.dumps(new_r2, ensure_ascii=False, indent=2), encoding="utf-8")
            with zipfile.ZipFile(r2_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for it in new_r2:
                    p = KT_DIR / it["filename"]
                    if p.exists():
                        zf.write(p, arcname=it["filename"])

    print("=" * 82)
    print("🧹 KÜB & RESMİ ÜST YAZI AYIKLAMASI TAMAMLANDI")
    print("=" * 82)
    print(f"• data/kub/ klasörüne taşınan KÜB PDF          : {moved_kub}")
    print(f"• data/zombi_ust_yazi/ klasörüne taşınan PDF   : {moved_zmb}")
    print(f"• quarantine_docs/ klasörüne alınan OCR JSON   : {moved_json}")
    print(f"• batch_index.json'dan çıkarılan kayıt         : {idx_removed}")
    print(f"• vlm_round2 paketinden çıkarılan KÜB/Zombi    : {r2_removed}")
    print("=" * 82)


def load_approved_set() -> set:
    if APPROVED_JSON_PATH.exists():
        try:
            data = json.loads(APPROVED_JSON_PATH.read_text(encoding="utf-8"))
            return set(data if isinstance(data, list) else data.keys())
        except Exception:
            return set()
    return set()


def save_approved_set(approved: set) -> None:
    APPROVED_JSON_PATH.write_text(json.dumps(sorted(approved), ensure_ascii=False, indent=2), encoding="utf-8")


def load_or_train_engine(profile_rows: List[dict]) -> core.UnifiedMedicalOcrEngine:
    for cand_cache in (LM_CACHE_PATH, ROOT / "_lm_cache.pkl"):
        if cand_cache.exists():
            t0 = time.perf_counter()
            with open(cand_cache, "rb") as f:
                engine = pickle.load(f)
            if core.ADMIN_DICT_PATH.exists():
                engine.admin_learned_dict = json.loads(core.ADMIN_DICT_PATH.read_text(encoding="utf-8"))
            print(f"⚡ Dil modeli önbellekten yüklendi ({cand_cache.name}): {len(engine.word_freq):,} kelime ({time.perf_counter()-t0:.2f} sn)")
            return engine

    clean_pdfs = [
        KT_DIR / r["filename"]
        for r in profile_rows[:900]
        if len(r.get("body_sections_found", [])) == 5
        and not r.get("ocr_candidate_pages")
        and (KT_DIR / r["filename"]).exists()
    ][:750]

    print(f"📚 Dil modeli {len(clean_pdfs)} temiz PDF'ten eğitiliyor...")
    t0 = time.perf_counter()
    engine = core.UnifiedMedicalOcrEngine()
    engine.train_from_corpus(clean_pdfs)
    with open(LM_CACHE_PATH, "wb") as f:
        pickle.dump(engine, f)
    print(f"   ✅ Model eğitildi ve önbelleğe kaydedildi ({time.perf_counter()-t0:.1f} sn)")
    return engine


def init_visual_verifier() -> core.DualStreamLineVisualVerifier:
    verifier = object.__new__(core.DualStreamLineVisualVerifier)
    verifier.reader = None
    use_gpu = False
    try:
        import torch
        use_gpu = torch.cuda.is_available()
    except Exception:
        use_gpu = False

    try:
        import easyocr
        verifier.reader = easyocr.Reader(["tr"], gpu=use_gpu, verbose=False)
        print(f"🚀 EasyOCR hazır (Donanım: {'CUDA GPU' if use_gpu else 'CPU'}).")
    except Exception as exc:
        print(f"⚠️ EasyOCR başlatılamadı: {exc}")
    return verifier


def ocr_zero_text_image_page(
    page: pymupdf.Page, verifier: core.DualStreamLineVisualVerifier
) -> List[dict]:
    if verifier.reader is None:
        return []
    try:
        import numpy as np
        zoom = 300.0 / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        results = verifier.reader.readtext(img, detail=1, paragraph=False)
        if not results:
            return []

        boxes = []
        for pts, txt, conf in results:
            if conf < 0.35 or not txt.strip():
                continue
            xs = [p[0] / zoom for p in pts]
            ys = [p[1] / zoom for p in pts]
            boxes.append({
                "text": txt.strip(),
                "x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys),
                "yc": (min(ys) + max(ys)) / 2.0,
                "h": max(ys) - min(ys),
            })

        boxes.sort(key=lambda b: (b["yc"], b["x0"]))
        grouped_lines: List[List[dict]] = []
        for b in boxes:
            if grouped_lines:
                prev_yc = sum(x["yc"] for x in grouped_lines[-1]) / len(grouped_lines[-1])
                tol = max(7.0, b["h"] * 0.55)
                if abs(b["yc"] - prev_yc) <= tol:
                    grouped_lines[-1].append(b)
                    continue
            grouped_lines.append([b])

        out_lines = []
        for row in grouped_lines:
            row.sort(key=lambda x: x["x0"])
            line_txt = " ".join(x["text"] for x in row).strip()
            if not line_txt or core.RE_PAGE_NUM_NOISE.fullmatch(line_txt):
                continue
            out_lines.append({
                "text": line_txt,
                "bbox": [
                    min(x["x0"] for x in row),
                    min(x["y0"] for x in row),
                    max(x["x1"] for x in row),
                    max(x["y1"] for x in row),
                ],
                "trace": ["IMAGE-ONLY-PAGE: 300 DPI tam sayfa OCR"],
            })
        return out_lines
    except Exception:
        return []


def collect_all_ocr_targets(profile_rows: List[dict], meta_by_pdf: Dict[str, dict]) -> List[Tuple[str, str]]:
    targets: List[Tuple[str, str]] = []
    seen = set()

    for r in profile_rows:
        fname = r.get("filename", "")
        if not fname or fname in seen or fname not in meta_by_pdf:
            continue
        if not (KT_DIR / fname).exists():
            continue

        has_ocr_pages = bool(r.get("ocr_candidate_pages"))
        missing_secs = len(r.get("body_sections_found", [])) < 5

        if has_ocr_pages:
            targets.append((fname, "image_only_or_low_text"))
            seen.add(fname)
        elif missing_secs:
            targets.append((fname, "dirty_embedded_ocr"))
            seen.add(fname)

    return targets


def infer_brand_and_title(meta_rec: dict, fname: str) -> Tuple[str, str]:
    raw_name = html.unescape((meta_rec.get("name") or Path(fname).stem)).strip()
    cleaned_full = re.sub(
        r"\s*[-–(]\s*(?:ÜRET[İI]M\s*YER[İI]|Ü\.?\s*Y\.?|KT\b).*$",
        "",
        raw_name,
        flags=re.IGNORECASE,
    ).strip()
    cleaned_full = cleaned_full.replace("®", "").replace("™", "")
    tokens = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9-]+", cleaned_full)
    brand_upper = core.tr_upper(tokens[0]) if tokens else Path(fname).stem.upper()
    return brand_upper, cleaned_full


def process_single_ocr_pdf(
    fname: str,
    category: str,
    meta_rec: dict,
    engine: core.UnifiedMedicalOcrEngine,
    verifier: core.DualStreamLineVisualVerifier,
) -> dict:
    pdf_path = KT_DIR / fname
    brand_upper, display_name = infer_brand_and_title(meta_rec, fname)
    saved_overrides = (
        json.loads(core.OVERRIDES_JSON_PATH.read_text(encoding="utf-8"))
        if core.OVERRIDES_JSON_PATH.exists()
        else {}
    )

    doc_payload = {
        "filename": fname,
        "drug_name": display_name,
        "brand_upper": brand_upper,
        "category": category,
        "pages": {},
        "ambiguous_items": [],
    }
    ambiguous_queue: List[core.AmbiguousTokenItem] = []

    total_w_before, total_w_after = [], []
    total_warnings = 0
    total_a_hits, total_b_hits, image_pages_cnt = 0, 0, 0

    with pymupdf.open(pdf_path) as doc:
        for pno in range(1, len(doc) + 1):
            page = doc[pno - 1]
            raw_lines, cutoff_hit = core.extract_ordered_clean_page_lines(page)

            if not raw_lines and not cutoff_hit:
                raw_lines = ocr_zero_text_image_page(page, verifier)
                if raw_lines:
                    image_pages_cnt += 1
                    before_lines = [x["text"] for x in raw_lines]
                    path_a_hits, path_b_hits = 0, 0
                else:
                    continue
            else:
                if not raw_lines:
                    if cutoff_hit:
                        break
                    continue
                before_lines = [x["text"] for x in raw_lines]
                path_a_hits, path_b_hits = verifier.enhance_page_lines(page, raw_lines, engine, brand_upper)

            repaired_raw = [
                core.repair_full_line(
                    x["text"],
                    l_idx,
                    pno,
                    fname,
                    brand_upper,
                    brand_upper,
                    engine,
                    ambiguous_queue,
                    prev_line=(raw_lines[l_idx - 1]["text"] if l_idx > 0 else ""),
                )
                for l_idx, x in enumerate(raw_lines)
            ]
            after_lines = core.normalize_list_bullets_on_page(repaired_raw)

            # Onarım sonrası temizlenen 'Ruhsat sahibi:' / 'Üretim yeri:' kuyruklarını da kes
            for f_i, f_ln in enumerate(after_lines):
                f_sk = core.ascii_skeleton(f_ln)
                if core.RE_FOOTER_START.search(f_sk) or re.match(r"^(?:ruhsat\s+sahibi|uretim\s+yeri)\b", f_sk):
                    after_lines = after_lines[:f_i]
                    before_lines = before_lines[:f_i]
                    raw_lines = raw_lines[:f_i]
                    cutoff_hit = True
                    break

            for l_i in range(len(after_lines)):
                ov_k = f"{fname}::{pno}::{l_i}"
                ov_val = saved_overrides.get(ov_k)
                if isinstance(ov_val, dict) and ov_val.get("orig") == before_lines[l_i]:
                    after_lines[l_i] = ov_val["text"]

            wb, cb = core.compute_estimated_quality(before_lines, engine, brand_upper)
            wa, ca = core.compute_estimated_quality(after_lines, engine, brand_upper)
            rep_c = sum(1 for b, a in zip(before_lines, after_lines) if b != a)
            warnings = [x.get("visual_warning", "") for x in raw_lines]
            warn_cnt = sum(1 for w in warnings if w)

            total_w_before.append(wb)
            total_w_after.append(wa)
            total_warnings += warn_cnt
            total_a_hits += path_a_hits
            total_b_hits += path_b_hits

            doc_payload["pages"][str(pno)] = {
                "before_lines": before_lines,
                "after_lines": after_lines,
                "w_qual_before": round(wb, 1),
                "w_qual_after": round(wa, 1),
                "c_qual_before": round(cb, 1),
                "c_qual_after": round(ca, 1),
                "repaired_lines": rep_c,
                "path_a_hits": path_a_hits,
                "path_b_hits": path_b_hits,
                "visual_warnings": warnings,
                "line_traces": [x.get("trace", []) for x in raw_lines],
            }
            if cutoff_hit:
                break

    doc_payload["ambiguous_items"] = [asdict(x) for x in ambiguous_queue]

    out_doc_path = DOCS_DIR / f"{Path(fname).stem}.json"
    out_doc_path.write_text(json.dumps(doc_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    avg_wb = round(sum(total_w_before) / max(len(total_w_before), 1), 1)
    avg_wa = round(sum(total_w_after) / max(len(total_w_after), 1), 1)

    return {
        "filename": fname,
        "drug_name": display_name,
        "category": category,
        "page_count": len(doc_payload["pages"]),
        "image_only_pages": image_pages_cnt,
        "avg_w_before": avg_wb,
        "avg_w_after": avg_wa,
        "path_a_hits": total_a_hits,
        "path_b_hits": total_b_hits,
        "warning_count": total_warnings,
        "red_alarm_count": 0,
        "ambiguous_count": len(ambiguous_queue),
    }


def _sorted_index_items() -> List[dict]:
    index_data: Dict[str, dict] = (
        json.loads(INDEX_JSON_PATH.read_text(encoding="utf-8")) if INDEX_JSON_PATH.exists() else {}
    )
    items = list(index_data.values())
    items.sort(key=lambda x: (-x.get("red_alarm_count", 0), x.get("avg_w_after", 100.0), -x.get("warning_count", 0)))
    return items


def build_index_html() -> str:
    items = _sorted_index_items()
    approved = load_approved_set()

    total_docs = len(items)
    vlm_cnt = sum(1 for x in items if str(x.get("ocr_engine", "")).startswith("Qwen2.5-VL"))
    red_cnt = sum(1 for x in items if x.get("red_alarm_count", 0) > 0)
    warn_cnt = sum(1 for x in items if x.get("warning_count", 0) > 0)
    app_cnt = sum(1 for x in items if x["filename"] in approved)

    rows = []
    for it in items:
        fn = it["filename"]
        wa = it["avg_w_after"]
        wb = it["avg_w_before"]
        r_c = it.get("red_alarm_count", 0)
        w_c = it.get("warning_count", 0)
        is_vlm = str(it.get("ocr_engine", "")).startswith("Qwen2.5-VL")
        is_app = fn in approved
        q_color = "#4ade80" if wa >= 95 else ("#fbbf24" if wa >= 90 else "#f87171")

        if is_vlm:
            cat_lbl = '<span class="vlm-pill">🤖 VLM</span>'
        elif it["category"] == "image_only_or_low_text":
            cat_lbl = "📷 Saf Görüntü"
        else:
            cat_lbl = "📄 Kirli Katman"

        warn_pills = []
        if r_c:
            warn_pills.append(f'<span class="red-pill">🔴 {r_c}</span>')
        if w_c:
            warn_pills.append(f'<span class="warn-pill">⚠️ {w_c}</span>')
        warn_html = " ".join(warn_pills) if warn_pills else "—"

        band = "lt90" if wa < 90 else ("90_95" if wa < 95 else "ge95")
        status_badge = '<span class="ok-pill">✅ Onaylı</span>' if is_app else ""
        vlm_flag = "1" if is_vlm else "0"
        red_flag = "1" if r_c > 0 else "0"
        warn_flag = "1" if w_c > 0 else "0"
        app_flag = "1" if is_app else "0"

        rows.append(f"""
        <tr class="drug-row"
            data-search="{html.escape((it['drug_name'] + ' ' + fn).lower())}"
            data-vlm="{vlm_flag}"
            data-red="{red_flag}"
            data-warn="{warn_flag}"
            data-band="{band}"
            data-app="{app_flag}">
          <td><b>{html.escape(it['drug_name'])}</b> {status_badge}<br><code style="color:#94a3b8;">{fn}</code></td>
          <td>{cat_lbl}</td>
          <td>{it['page_count']} s.</td>
          <td>%{wb:.1f} &rarr; <b style="color:{q_color};">%{wa:.1f}</b></td>
          <td>A:{it['path_a_hits']} / B:{it['path_b_hits']}</td>
          <td>{warn_html}</td>
          <td>
            <a href="/doc/{urllib.parse.quote(fn)}" class="btn-open">🔍 İncele</a>
            <a href="/pdf/{urllib.parse.quote(fn)}" target="_blank" class="btn-pdf">📄 PDF</a>
          </td>
        </tr>
        """)

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>ProspektAsistan — OCR Gerçek Denetim Paneli</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  .container {{ max-width: 1480px; margin: 0 auto; }}
  .stats {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 16px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .val {{ font-size: 26px; font-weight: 700; color: #38bdf8; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .f-btn {{ background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 7px 13px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  .f-btn.active {{ background: #2563eb; color: #fff; border-color: #3b82f6; }}
  .search-inp {{ width: 100%; padding: 11px 14px; border-radius: 8px; border: 1px solid #334155; background: #020617; color: #fff; font-size: 14px; margin-bottom: 14px; box-sizing: border-box; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; font-size: 13.5px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 9px 12px; text-align: left; }}
  th {{ background: #020617; color: #38bdf8; }}
  tr:hover {{ background: #263348; }}
  .btn-open {{ background: #16a34a; color: #fff; text-decoration: none; padding: 5px 11px; border-radius: 6px; font-weight: 600; font-size: 12.5px; margin-right: 5px; }}
  .btn-pdf {{ background: #1e3a8a; color: #fff; text-decoration: none; padding: 5px 10px; border-radius: 6px; font-weight: 600; font-size: 12.5px; }}
  .red-pill {{ background: #7f1d1d; color: #fecaca; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .warn-pill {{ background: #78350f; color: #fde68a; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .vlm-pill {{ background: #4c1d95; color: #ddd6fe; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .ok-pill {{ background: #14532d; color: #86efac; padding: 1px 7px; border-radius: 999px; font-size: 11px; margin-left: 6px; }}
</style>
</head>
<body>
<div class="container">
  <h1>🏥 ProspektAsistan — OCR Gerçek Denetim Paneli (<span id="visCount">{total_docs}</span> / {total_docs} KT)</h1>
  <div class="stats">
    <div class="card"><div class="val">{total_docs}</div><div>Aktif KT (KÜB & Üst Yazı Hariç)</div></div>
    <div class="card"><div class="val" style="color:#c4b5fd;">{vlm_cnt}</div><div>Qwen2.5-VL İşlenen</div></div>
    <div class="card"><div class="val" style="color:#f87171;">{red_cnt}</div><div>🔴 Kırmızı Alarmlı Belge</div></div>
    <div class="card"><div class="val" style="color:#fbbf24;">{warn_cnt}</div><div>⚠️ Uyarı Bayraklı Belge</div></div>
    <div class="card"><div class="val" style="color:#4ade80;">{app_cnt}</div><div>✅ Gözle Onaylanan</div></div>
  </div>
  <div class="filters">
    <button class="f-btn active" onclick="setFilter('all', this)">Tümü ({total_docs})</button>
    <button class="f-btn" onclick="setFilter('red', this)">🔴 Kırmızı Alarm ({red_cnt})</button>
    <button class="f-btn" onclick="setFilter('vlm', this)">🤖 VLM ({vlm_cnt})</button>
    <button class="f-btn" onclick="setFilter('warn', this)">⚠️ Uyarılı ({warn_cnt})</button>
    <button class="f-btn" onclick="setFilter('lt90', this)">&lt;%90</button>
    <button class="f-btn" onclick="setFilter('90_95', this)">%90–95</button>
    <button class="f-btn" onclick="setFilter('ge95', this)">&ge;%95</button>
    <button class="f-btn" onclick="setFilter('unapp', this)">⏳ Onaylanmamış</button>
    <button class="f-btn" onclick="setFilter('app', this)">✅ Onaylı ({app_cnt})</button>
  </div>
  <input id="searchBox" class="search-inp" type="text" placeholder="İlaç adı veya dosya adı ara...">
  <table>
    <tr>
      <th>İlaç & Dosya</th><th>Motor / Tür</th><th>Sayfa</th><th>Kelime Skoru</th><th>Görsel OCR</th><th>Uyarı / Alarm</th><th>İşlem</th>
    </tr>
    {"".join(rows)}
  </table>
</div>
<script>
let curFilter = 'all';
function setFilter(f, btn) {{
  curFilter = f;
  document.querySelectorAll('.f-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyFilters();
}}
function applyFilters() {{
  const q = document.getElementById('searchBox').value.toLowerCase();
  let vis = 0;
  document.querySelectorAll('.drug-row').forEach(tr => {{
    let ok = tr.getAttribute('data-search').includes(q);
    if (ok && curFilter === 'red') ok = tr.getAttribute('data-red') === '1';
    if (ok && curFilter === 'vlm') ok = tr.getAttribute('data-vlm') === '1';
    if (ok && curFilter === 'warn') ok = tr.getAttribute('data-warn') === '1';
    if (ok && (curFilter === 'lt90' || curFilter === '90_95' || curFilter === 'ge95')) ok = tr.getAttribute('data-band') === curFilter;
    if (ok && curFilter === 'unapp') ok = tr.getAttribute('data-app') === '0';
    if (ok && curFilter === 'app') ok = tr.getAttribute('data-app') === '1';
    tr.style.display = ok ? '' : 'none';
    if (ok) vis++;
  }});
  document.getElementById('visCount').innerText = vis;
}}
document.getElementById('searchBox').addEventListener('input', applyFilters);
</script>
</body>
</html>"""


def build_single_doc_html(fname: str) -> str:
    doc_path = DOCS_DIR / f"{Path(fname).stem}.json"
    if not doc_path.exists():
        return "<h1>Belge bulunamadı</h1>"
    d_info = json.loads(doc_path.read_text(encoding="utf-8"))
    d_title = d_info["drug_name"]
    pdf_url = f"/pdf/{urllib.parse.quote(fname)}"
    approved = load_approved_set()
    is_approved = fname in approved

    items = _sorted_index_items()
    fns = [x["filename"] for x in items]
    next_fn = ""
    if fname in fns:
        pos = fns.index(fname)
        for cand in fns[pos + 1 :] + fns[:pos]:
            if cand not in approved:
                next_fn = cand
                break

    has_any_emb = any(bool(pi.get("embedded_lines")) for pi in d_info["pages"].values())
    w_eng = d_info.get("witness_engine", "Tesseract tessdata_best")
    yazim_total = 0

    cards_html = []
    for pno, p_info in d_info["pages"].items():
        wb, wa = p_info["w_qual_before"], p_info["w_qual_after"]
        cb, ca = p_info["c_qual_before"], p_info["c_qual_after"]
        before_lines = p_info["before_lines"]
        after_lines = p_info["after_lines"]
        witness_lines = p_info.get("witness_lines")
        emb_lines = p_info.get("embedded_lines") or []
        left_lines = witness_lines if witness_lines else before_lines
        left_title = f"🛡️ ŞAHİT ({w_eng})" if witness_lines else "❌ ÖNCE (Ham Katman)"

        warnings = p_info.get("visual_warnings", [""] * len(after_lines))
        traces = p_info.get("line_traces", [[] for _ in after_lines])
        p_reds = p_info.get("red_alarm_count", 0)
        a_wc = p_info.get("after_wc") or len(re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", " ".join(after_lines)))
        w_wc = p_info.get("witness_wc") or (len(re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", " ".join(witness_lines))) if witness_lines else 0)
        r_wc = p_info.get("vlm_raw_wc") or a_wc
        cov = round((a_wc / w_wc) * 100.0, 1) if w_wc > 0 else 100.0
        cov_bad = (w_wc >= 25 and (cov < 88.0 or cov > 122.0))
        wc_cls = "red-pill" if cov_bad else "pill"
        wc_pill = (
            f'<span class="{wc_cls}">📊 Kelime: Ham {r_wc} &rarr; Son {a_wc} | Şahit {w_wc} (%{cov})</span>'
            if w_wc else f'<span class="pill">📊 Kelime: {a_wc}</span>'
        )

        edit_divs = []
        for idx, (b_l, a_l) in enumerate(zip(before_lines, after_lines)):
            w_msg = warnings[idx] if idx < len(warnings) else ""
            tr_list = traces[idx] if idx < len(traces) else []
            is_red = "🔴" in w_msg
            cls = "line-red" if is_red else ("line-warn" if w_msg else ("line-repaired" if b_l != a_l else "line-clean"))
            tip = f"Orijinal: {b_l}" + (f" | Trace: {'; '.join(tr_list)}" if tr_list else "") + (f" | UYARI: {w_msg}" if w_msg else "")
            alarm_flag = "1" if w_msg else "0"

            alarm_blocks = []
            if w_msg:
                parts = [p.strip(" |") for p in re.split(r"\s*\|\s*(?=[🔴🟡])", w_msg) if p.strip(" |")]
                for part in parts:
                    p_is_red = "🔴" in part
                    a_cls = "alarm-red" if p_is_red else "alarm-warn"
                    m = re.search(r"VLM:\s*'([^']*)'\s*↔\s*(?:PP-OCRv6|ŞAHİT):\s*'([^']*)'", part)
                    btns = []
                    if m:
                        old_v, new_v = m.group(1), m.group(2)
                        is_yazim = part.startswith("🟡 YAZIM")
                        if old_v == "∅" and new_v and new_v != "∅":
                            btns.append(
                                f'<button type="button" class="btn-act btn-apply" '
                                f'data-mode="append" data-old="" data-new="{html.escape(new_v)}" '
                                f'data-alarm="{html.escape(part)}" onclick="applyAlarm(this)">➕ Sona Ekle</button>'
                            )
                        elif old_v and old_v != "∅" and new_v and new_v != "∅":
                            y_cls = " btn-yazim-auto" if is_yazim else ""
                            if is_yazim:
                                yazim_total += 1
                            btns.append(
                                f'<button type="button" class="btn-act btn-apply{y_cls}" '
                                f'data-mode="replace" data-old="{html.escape(old_v)}" data-new="{html.escape(new_v)}" '
                                f'data-alarm="{html.escape(part)}" onclick="applyAlarm(this)">⚡ Uygula</button>'
                            )
                    btns.append(
                        f'<button type="button" class="btn-act btn-dismiss" '
                        f'data-alarm="{html.escape(part)}" onclick="dismissAlarm(this)" '
                        f'title="Metne dokunmadan bu alarmı kapat">✓ Geç</button>'
                    )
                    alarm_blocks.append(
                        f'<div class="alarm-note {a_cls}">'
                        f'<span class="alarm-txt">{html.escape(part)}</span>'
                        f'<span class="alarm-btns">{"".join(btns)}</span></div>'
                    )

            edit_divs.append(
                f'<div class="line-wrap" data-alarm="{alarm_flag}">'
                f'<div class="edit-line {cls}" contenteditable="true" spellcheck="false" '
                f'data-fn="{html.escape(fname)}" data-page="{pno}" data-idx="{idx}" '
                f'title="{html.escape(tip)}">{html.escape(a_l)}</div>'
                f'{"".join(alarm_blocks)}</div>'
            )

        emb_col_html = ""
        if has_any_emb:
            emb_body = html.escape("\n".join(emb_lines)) if emb_lines else "(Bu sayfada gömülü PDF metni yok — saf görüntü)"
            emb_col_html = f"""
            <div class="col col-emb">
              <div class="col-title">📄 HAM PDF KATMANI (VLM Öncesi)</div>
              <pre>{emb_body}</pre>
            </div>
            """

        cols_cls = "cols cols-3" if has_any_emb else "cols cols-2"
        red_pill = f'<span class="red-pill" style="margin-left:8px;">🔴 {p_reds} Kırmızı</span>' if p_reds else ""
        cards_html.append(f"""
        <div class="compare-card">
          <div class="card-header">
            <div>
              <b>Sayfa {pno}</b>
              <span class="pill">Kelime: %{wb:.1f} &rarr; %{wa:.1f}</span>
              <span class="pill">Karakter: %{cb:.1f} &rarr; %{ca:.1f}</span>
              {red_pill} {wc_pill}
              <span style="font-size:12px; color:#94a3b8; margin-left:6px;">Yol-A: {p_info.get('path_a_hits', 0)} | Yol-B: {p_info.get('path_b_hits', 0)}</span>
            </div>
            <a href="{pdf_url}#page={pno}" target="_blank" class="btn-pdf">📄 PDF Sayfa {pno}'i Aç</a>
          </div>
          <div class="{cols_cls}">
            <div class="col col-old">
              <div class="col-title">{html.escape(left_title)}</div>
              <pre>{html.escape(chr(10).join(left_lines))}</pre>
            </div>
            {emb_col_html}
            <div class="col col-new">
              <div class="col-title">
                <span>✅ SONRA (Manuel tıkla-düzelt veya ⚡ Uygula &rarr; JSON'a anında kaydolur)</span>
                <span id="save_badge_{pno}" class="save-toast">💾 JSON'a Kaydedildi</span>
              </div>
              <div class="editable-container">{"".join(edit_divs)}</div>
            </div>
          </div>
        </div>
        """)

    engine_tag = d_info.get("ocr_engine", "EasyOCR/Gömülü")
    next_btn = (
        '<button class="btn-next" onclick="approveDoc(true)">✅ Onayla &amp; Sonrakine Geç &rarr;</button>'
        if next_fn else ""
    )
    yazim_bulk_btn = (
        f'<button id="bulkYazimBtn" class="btn-bulk" onclick="applyAllYazim()">⚡ Tüm 🟡 YAZIM ({yazim_total}) Uygula</button>'
        if yazim_total > 0 else ""
    )
    emb_toggle_html = (
        '<label style="font-size:12.5px; color:#93c5fd; cursor:pointer; font-weight:600;">'
        '<input type="checkbox" id="embToggle" checked onchange="toggleEmbCol(this.checked)"> 📄 Ham PDF (3\'lü)</label>'
        if has_any_emb else '<span style="font-size:12px; color:#64748b;">📷 Saf görüntü (ham katman yok)</span>'
    )
    ok_bg = "#15803d" if is_approved else "#334155"
    ok_txt = "✅ Onaylandı" if is_approved else "⬜ Onayla"

    js_cfg = (
        f"const DOC_FN = {json.dumps(fname)};\n"
        f"const NEXT_FN = {json.dumps(next_fn)};\n"
        f"let isApp = {'true' if is_approved else 'false'};\n"
    )
    js_logic = r"""
function toggleEmbCol(show) {
  document.querySelectorAll('.col-emb').forEach(el => el.style.display = show ? '' : 'none');
  document.querySelectorAll('.cols').forEach(el => {
    el.classList.toggle('cols-3', show);
    el.classList.toggle('cols-2', !show);
  });
}
function toggleAlarmsOnly(checked) {
  document.querySelectorAll('.line-wrap').forEach(w => {
    w.style.display = (checked && w.getAttribute('data-alarm') === '0') ? 'none' : '';
  });
}
function showSaveToast(page) {
  const badge = document.getElementById('save_badge_' + page);
  if (badge) { badge.style.display = 'inline-block'; setTimeout(() => badge.style.display = 'none', 1800); }
}
async function postLineEdit(el, resolvedAlarm = "") {
  const fn = el.getAttribute('data-fn');
  const page = el.getAttribute('data-page');
  const idx = el.getAttribute('data-idx');
  const saveGlobal = document.getElementById('globalToggle').checked;
  const res = await fetch('/api/edit_line', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      filename: fn, page: page, line_idx: idx,
      new_text: el.innerText.trim(), save_global: saveGlobal,
      resolved_alarm: resolvedAlarm
    })
  });
  if (res.ok) showSaveToast(page);
  return res.ok;
}
function refreshWrapStyle(wrap) {
  const left = wrap.querySelectorAll('.alarm-note');
  const el = wrap.querySelector('.edit-line');
  if (left.length === 0) {
    wrap.setAttribute('data-alarm', '0');
    el.classList.remove('line-red', 'line-warn');
    el.classList.add('line-repaired');
    if (document.getElementById('alarmOnlyToggle').checked) wrap.style.display = 'none';
  } else if (!Array.from(left).some(n => n.classList.contains('alarm-red'))) {
    el.classList.remove('line-red');
    el.classList.add('line-warn');
  }
}
function replaceTokenSafe(text, oldStr, newStr) {
  const esc = oldStr.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp('(?<![A-Za-zÇĞİÖŞÜçğıöşü0-9])' + esc + '(?![A-Za-zÇĞİÖŞÜçğıöşü0-9])');
  if (re.test(text)) return text.replace(re, () => newStr);
  if (text.includes(oldStr)) return text.replace(oldStr, () => newStr);
  return null;
}
async function applyAlarm(btn) {
  const note = btn.closest('.alarm-note');
  const wrap = btn.closest('.line-wrap');
  const el = wrap.querySelector('.edit-line');
  const mode = btn.getAttribute('data-mode');
  const oldStr = btn.getAttribute('data-old');
  const newStr = btn.getAttribute('data-new');
  const alarmText = btn.getAttribute('data-alarm');
  let cur = el.innerText.trim();
  let updated = null;
  if (mode === 'append') {
    updated = cur + (cur.endsWith(' ') ? '' : ' ') + newStr;
  } else {
    updated = replaceTokenSafe(cur, oldStr, newStr);
  }
  if (updated === null) {
    el.focus();
    btn.innerText = '⚠️ Manuel düzenle';
    return false;
  }
  el.innerText = updated;
  const ok = await postLineEdit(el, alarmText);
  if (ok) {
    note.remove();
    refreshWrapStyle(wrap);
  }
  return ok;
}
async function dismissAlarm(btn) {
  const note = btn.closest('.alarm-note');
  const wrap = btn.closest('.line-wrap');
  const el = wrap.querySelector('.edit-line');
  const alarmText = btn.getAttribute('data-alarm');
  const ok = await postLineEdit(el, alarmText);
  if (ok) {
    note.remove();
    refreshWrapStyle(wrap);
  }
}
async function applyAllYazim() {
  const btns = Array.from(document.querySelectorAll('.btn-yazim-auto'));
  const bulkBtn = document.getElementById('bulkYazimBtn');
  if (bulkBtn) bulkBtn.disabled = true;
  let done = 0;
  for (const b of btns) {
    if (document.body.contains(b)) {
      const ok = await applyAlarm(b);
      if (ok) done++;
    }
  }
  if (bulkBtn) bulkBtn.innerText = '✅ ' + done + ' Yazım Uygulandı';
}
async function approveDoc(goNext) {
  const targetState = goNext ? true : !isApp;
  const res = await fetch('/api/approve_doc', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filename: DOC_FN, approved: targetState })
  });
  if (res.ok) {
    isApp = targetState;
    const btn = document.getElementById('appBtn');
    btn.innerText = isApp ? '✅ Onaylandı' : '⬜ Onayla';
    btn.style.background = isApp ? '#15803d' : '#334155';
    if (goNext && NEXT_FN) {
      window.location.href = '/doc/' + encodeURIComponent(NEXT_FN);
    }
  }
}
document.querySelectorAll('.edit-line').forEach(el => {
  el.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); el.blur(); } });
  el.addEventListener('blur', async () => { await postLineEdit(el); });
});
"""

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>{html.escape(d_title)} — OCR İnceleme</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
  .container {{ max-width: 1760px; margin: 0 auto; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 18px; position: sticky; top: 0; background: #0f172a; padding: 10px 0; z-index: 10; border-bottom: 1px solid #334155; }}
  .btn-back {{ background: #334155; color: #fff; text-decoration: none; padding: 7px 14px; border-radius: 6px; font-weight: 600; font-size: 13px; }}
  .btn-pdf {{ background: #1e3a8a; color: #fff; text-decoration: none; padding: 5px 12px; border-radius: 6px; font-size: 12.5px; font-weight: 600; }}
  .btn-ok {{ background: {ok_bg}; color: #fff; border: none; padding: 7px 14px; border-radius: 6px; font-weight: 600; font-size: 13px; cursor: pointer; }}
  .btn-next {{ background: #2563eb; color: #fff; border: none; padding: 7px 14px; border-radius: 6px; font-weight: 600; font-size: 13px; cursor: pointer; margin-left: 4px; }}
  .btn-bulk {{ background: #b45309; color: #fff; border: none; padding: 7px 13px; border-radius: 6px; font-weight: 600; font-size: 12.5px; cursor: pointer; }}
  .btn-bulk:hover {{ background: #d97706; }}
  .compare-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; margin-bottom: 22px; overflow: hidden; }}
  .card-header {{ background: #020617; padding: 12px 18px; border-bottom: 1px solid #334155; color: #38bdf8; display:flex; justify-content:space-between; align-items:center; }}
  .pill {{ background: #0f172a; border: 1px solid #1e3a8a; color: #86efac; padding: 2px 9px; border-radius: 999px; font-size: 12px; margin-left: 8px; }}
  .red-pill {{ background: #7f1d1d; color: #fecaca; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .cols {{ display: grid; }}
  .cols-2 {{ grid-template-columns: 1fr 1fr; }}
  .cols-3 {{ grid-template-columns: 1fr 1fr 1fr; }}
  .col {{ padding: 14px; overflow-x: auto; }}
  .col-old {{ border-right: 1px solid #334155; background: #1a1118; }}
  .col-emb {{ border-right: 1px solid #334155; background: #111827; }}
  .col-new {{ background: #0d1f1a; }}
  .col-title {{ font-weight: 700; font-size: 13px; margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid #334155; display:flex; justify-content:space-between; }}
  pre {{ white-space: pre-wrap; font-size: 12px; line-height: 1.6; margin: 0; font-family: Consolas, monospace; }}
  .editable-container {{ font-family: Consolas, monospace; font-size: 12.5px; line-height: 1.6; }}
  .edit-line {{ padding: 1px 6px; border-radius: 4px; border: 1px solid transparent; white-space: pre-wrap; }}
  .line-repaired {{ background: rgba(22, 163, 74, 0.12); border-left: 2px solid #4ade80; }}
  .line-warn {{ background: rgba(245, 158, 11, 0.18); border-left: 3px solid #f59e0b; }}
  .line-red {{ background: rgba(239, 68, 68, 0.25); border-left: 3px solid #ef4444; }}
  .alarm-note {{ font-family: 'Segoe UI', system-ui, sans-serif; font-size: 11.5px; padding: 3px 8px; margin: 2px 0 4px 6px; border-radius: 4px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .alarm-red {{ background: rgba(127, 29, 29, 0.65); color: #fecaca; }}
  .alarm-warn {{ background: rgba(120, 53, 15, 0.55); color: #fde68a; }}
  .alarm-btns {{ display: flex; gap: 5px; flex-shrink: 0; }}
  .btn-act {{ border: none; border-radius: 4px; padding: 2px 8px; font-size: 11px; font-weight: 600; cursor: pointer; }}
  .btn-apply {{ background: #16a34a; color: #fff; }}
  .btn-apply:hover {{ background: #22c55e; }}
  .btn-dismiss {{ background: #475569; color: #e2e8f0; }}
  .btn-dismiss:hover {{ background: #64748b; }}
  .edit-line:hover {{ border-color: #38bdf8; cursor: text; }}
  .edit-line:focus {{ outline: none; border-color: #f59e0b; background: #020617; color: #fde68a; }}
  .save-toast {{ display: none; background: #16a34a; color: #fff; padding: 2px 8px; border-radius: 4px; font-size: 11.5px; }}
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div>
      <a href="/" class="btn-back">&larr; Liste</a>
      <span style="font-size:17px; font-weight:700; margin-left:10px;">{html.escape(d_title)}</span>
      <code style="color:#94a3b8; margin-left:6px;">{fname}</code>
      <span class="pill">{html.escape(engine_tag)}</span>
    </div>
    <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
      {emb_toggle_html}
      {yazim_bulk_btn}
      <label style="font-size:12.5px; color:#fca5a5; cursor:pointer; font-weight:600;">
        <input type="checkbox" id="alarmOnlyToggle" onchange="toggleAlarmsOnly(this.checked)"> 🔴/🟡 Sadece Alarmlar
      </label>
      <label style="font-size:12.5px; color:#cbd5e1; cursor:pointer;">
        <input type="checkbox" id="globalToggle"> Genel sözlüğe ekle
      </label>
      <button id="appBtn" class="btn-ok" onclick="approveDoc(false)">{ok_txt}</button>
      {next_btn}
    </div>
  </div>
  {"".join(cards_html)}
</div>
<script>
{js_cfg}
{js_logic}
</script>
</body>
</html>"""

class BatchAdminHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(build_index_html().encode("utf-8"))
            return

        if parsed.path.startswith("/doc/"):
            fname = Path(urllib.parse.unquote(parsed.path[5:])).name
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(build_single_doc_html(fname).encode("utf-8"))
            return

        if parsed.path.startswith("/pdf/"):
            fname = Path(urllib.parse.unquote(parsed.path[5:])).name
            pdf_file = KT_DIR / fname
            if pdf_file.exists():
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition", f'inline; filename="{fname}"')
                self.end_headers()
                self.wfile.write(pdf_file.read_bytes())
                return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/approve_doc":
            fname = body.get("filename", "")
            flag = bool(body.get("approved", True))
            approved = load_approved_set()
            if flag:
                approved.add(fname)
            else:
                approved.discard(fname)
            save_approved_set(approved)
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True}).encode("utf-8"))
            return

        if self.path == "/api/edit_line":
            fname = body.get("filename")
            page_str = str(body.get("page"))
            line_idx = int(body.get("line_idx"))
            new_text = body.get("new_text", "").strip()
            save_global = bool(body.get("save_global", False))
            resolved_alarm = body.get("resolved_alarm", "").strip()

            doc_path = DOCS_DIR / f"{Path(fname).stem}.json"
            if doc_path.exists():
                doc_data = json.loads(doc_path.read_text(encoding="utf-8"))
                if page_str in doc_data["pages"]:
                    pinfo = doc_data["pages"][page_str]
                    after_list = pinfo["after_lines"]
                    before_list = pinfo["before_lines"]
                    if 0 <= line_idx < len(after_list):
                        prev_text = after_list[line_idx]
                        orig_line_text = before_list[line_idx] if line_idx < len(before_list) else ""
                        after_list[line_idx] = new_text

                        if resolved_alarm:
                            warns = pinfo.get("visual_warnings", [])
                            if 0 <= line_idx < len(warns) and warns[line_idx]:
                                parts = [
                                    p.strip(" |")
                                    for p in re.split(r"\s*\|\s*(?=[🔴🟡])", warns[line_idx])
                                    if p.strip(" |")
                                ]
                                parts = [p for p in parts if p != resolved_alarm]
                                warns[line_idx] = " | ".join(parts)
                                pinfo["visual_warnings"] = warns
                                pinfo["red_alarm_count"] = sum(w.count("🔴") for w in warns)

                        doc_path.write_text(json.dumps(doc_data, ensure_ascii=False, indent=2), encoding="utf-8")

                        if resolved_alarm and INDEX_JSON_PATH.exists():
                            idx_data = json.loads(INDEX_JSON_PATH.read_text(encoding="utf-8"))
                            if fname in idx_data:
                                all_w = [w for pi in doc_data["pages"].values() for w in pi.get("visual_warnings", [])]
                                idx_data[fname]["warning_count"] = sum(1 for w in all_w if w)
                                idx_data[fname]["red_alarm_count"] = sum(w.count("🔴") for w in all_w)
                                INDEX_JSON_PATH.write_text(
                                    json.dumps(idx_data, ensure_ascii=False, indent=2), encoding="utf-8"
                                )

                        if new_text != prev_text:
                            overrides = (
                                json.loads(core.OVERRIDES_JSON_PATH.read_text(encoding="utf-8"))
                                if core.OVERRIDES_JSON_PATH.exists()
                                else {}
                            )
                            overrides[f"{fname}::{page_str}::{line_idx}"] = {
                                "orig": orig_line_text,
                                "text": new_text,
                            }
                            core.OVERRIDES_JSON_PATH.write_text(
                                json.dumps(overrides, ensure_ascii=False, indent=2), encoding="utf-8"
                            )

                            if save_global:
                                old_t = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§]+", prev_text)
                                new_t = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§]+", new_text)
                                if len(old_t) == len(new_t):
                                    ad = (
                                        json.loads(core.ADMIN_DICT_PATH.read_text(encoding="utf-8"))
                                        if core.ADMIN_DICT_PATH.exists()
                                        else {}
                                    )
                                    for ow, nw in zip(old_t, new_t):
                                        if ow != nw:
                                            ad[ow] = nw
                                    core.ADMIN_DICT_PATH.write_text(
                                        json.dumps(ad, ensure_ascii=False, indent=2), encoding="utf-8"
                                    )

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True}).encode("utf-8"))

def main():
    parser = argparse.ArgumentParser(description="TİTCK Toplu OCR Onarım & Gerçek Denetim Paneli")
    parser.add_argument("--limit", type=int, default=0, help="İşlenecek maksimum yeni PDF sayısı (0 = hepsi)")
    parser.add_argument("--force", action="store_true", help="Önceden işlenen PDF'leri yeniden işle")
    parser.add_argument("--ui-only", action="store_true", help="Sadece mevcut sonuçlarla Admin Panelini aç")
    parser.add_argument("--no-ui", action="store_true", help="Colab/headless ortamda web sunucusu açmadan bitir")
    parser.add_argument("--quarantine-non-kt", action="store_true", help="16 KÜB ve 2 üst yazıyı taşıyıp indekslerden düş")
    parser.add_argument("--kt-dir", type=str, default="", help="PDF klasörü yolu")
    parser.add_argument("--out-dir", type=str, default="", help="Çıktı klasörü yolu")
    args = parser.parse_args()

    configure_paths(args.kt_dir, args.out_dir)
    BATCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if args.quarantine_non_kt:
        quarantine_non_kt_documents()
        return

    if not args.ui_only:
        meta_list = json.loads(META_FILE.read_text(encoding="utf-8"))
        meta_by_pdf = {r["kt_pdf"]: r for r in meta_list if r.get("kt_pdf")}
        profile_rows = [json.loads(line) for line in open(PROFIL_FILE, "r", encoding="utf-8")]

        targets = collect_all_ocr_targets(profile_rows, meta_by_pdf)
        index_data: Dict[str, dict] = (
            json.loads(INDEX_JSON_PATH.read_text(encoding="utf-8")) if INDEX_JSON_PATH.exists() else {}
        )

        pending = [
            (fn, cat) for fn, cat in targets
            if args.force or not (DOCS_DIR / f"{Path(fn).stem}.json").exists()
        ]
        if args.limit > 0:
            pending = pending[: args.limit]

        print("=" * 88)
        print(f"🔎 Toplam OCR Adayı: {len(targets)} PDF | Önceden İşlenen: {len(targets) - len(pending)} | Kuyrukta: {len(pending)}")
        print("=" * 88)

        if pending:
            engine = load_or_train_engine(profile_rows)
            verifier = init_visual_verifier()
            t_batch = time.perf_counter()

            for idx, (fname, cat) in enumerate(pending, 1):
                t_file = time.perf_counter()
                try:
                    summary = process_single_ocr_pdf(fname, cat, meta_by_pdf[fname], engine, verifier)
                    index_data[fname] = summary
                    INDEX_JSON_PATH.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")
                    elapsed = time.perf_counter() - t_file
                    print(
                        f"[{idx:>4}/{len(pending)}] {summary['drug_name'][:36]:<36} | "
                        f"S:{summary['page_count']:>2} | "
                        f"%{summary['avg_w_before']:>4.1f} -> %{summary['avg_w_after']:>5.1f} | "
                        f"A:{summary['path_a_hits']:>3} B:{summary['path_b_hits']:>2} | "
                        f"Uyarı:{summary['warning_count']:>2} ({elapsed:.1f}s)",
                        flush=True,
                    )
                    if idx % 40 == 0:
                        gc.collect()
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                except KeyboardInterrupt:
                    print("\n⏸️ İşlem durduruldu; şimdiye kadar işlenenler kaydedildi.")
                    break
                except Exception as exc:
                    print(f"[{idx:>4}/{len(pending)}] ⚠️ HATA ({fname}): {exc}", flush=True)

            print(f"\n✅ Parti tamamlandı ({(time.perf_counter() - t_batch) / 60:.1f} dk).")

    if args.no_ui:
        return

    url = f"http://localhost:{BATCH_PORT}"
    print("=" * 88)
    print(f"🌐 GERÇEK DENETİM PANELİ AÇILDI: {url}")
    print(f"   • Çıktı Klasörü: {DOCS_DIR.resolve()}")
    print("   (Kapatmak için Ctrl+C)")
    print("=" * 88)
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    server = HTTPServer(("127.0.0.1", BATCH_PORT), BatchAdminHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 Panel kapatıldı.")


if __name__ == "__main__":
    main()