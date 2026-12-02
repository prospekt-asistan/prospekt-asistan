#!/usr/bin/env python3
"""
image_page_ocr.py
Metin katmanı olmayan (saf görüntü) PDF sayfaları için OCR yardımcıları + teşhis aracı.

1) TEŞHİS (önce bunu çalıştır, ~1 dk):
     python image_page_ocr.py data/kt/1538890d19583.pdf --page 1 --out ocr_debug
     python image_page_ocr.py data/kt/1538890d19583.pdf --page 1 --truth dogru_sayfa1.txt

2) DROP-IN (batch_ocr_runner.py -> process_single_ocr_pdf içinde):
     from image_page_ocr import ocr_image_page_v2
     ...
     if not raw_lines and not cutoff_hit:
         raw_lines, cutoff_hit = ocr_image_page_v2(page, verifier.reader)
         if raw_lines:
             image_pages_cnt += 1
             path_a_hits, path_b_hits = 0, 0
         elif cutoff_hit:
             break
         else:
             continue

Eski ocr_zero_text_image_page'den farkları:
  - conf < 0.35 satırları SİLMEZ; 'visual_warning' ile işaretler (inceleme panelinde sarı görünür)
  - sayı/birim içeren satırlarda güven < 0.90 ise uyarı verir (ilaçta doz hatası riski)
  - EasyOCR algılama eşiklerini gevşetir, arka planı düzleştirip kontrast/keskinlik artırır
  - 2 varyantı dener, sayfa başına en iyi skorlu olanı seçer (skor = sum(güven * karakter))
  - 'Ruhsat sahibi / Üretim yeri' bloğunu bulanık eşleşmeyle kesip cutoff_hit döndürür
  - OCR hatasını sessizce yutmaz, stderr'e yazar
"""
from __future__ import annotations

import argparse
import difflib
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymupdf

# EasyOCR varsayılanları (text_threshold=0.7, low_text=0.4, canvas_size=2560) bulanık/italik
# taramada kutu üretmeyebilir. Gevşetilmiş ayar:
EASY_RELAXED: Dict[str, float] = dict(
    text_threshold=0.5,
    low_text=0.3,
    link_threshold=0.4,
    contrast_ths=0.3,
    adjust_contrast=0.7,
    canvas_size=3600,
    mag_ratio=1.0,
)

# (ad, dpi, ön-işleme?, easyocr kwargs)
VARIANTS = [
    ("raw300_default", 300, False, {}),            # şu anki davranış
    ("enh300_relaxed", 300, True, EASY_RELAXED),   # önerilen
    ("enh200_relaxed", 200, True, EASY_RELAXED),   # sadece teşhiste
]

MIN_KEEP = 0.10      # bunun altı kutu = gürültü, atılır
LOW_CONF = 0.50      # satır ortalaması bunun altındaysa uyarı
NUM_CONF = 0.90      # sayı içeren satırda bunun altındaysa uyarı
FOOTER_KEYS = ("ruhsat sahibi", "uretim yeri")
FOOTER_SIM = 0.55

_TR_ASCII = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_PAGE_NUM = re.compile(r"\s*(?:sayfa\s*)?\d{1,3}(?:\s*/\s*\d{1,3})?\s*", re.IGNORECASE)


def _skel(s: str) -> str:
    s = s.replace("İ", "i").replace("I", "ı").lower()
    return s.translate(_TR_ASCII)


def _render(page: pymupdf.Page, zoom: float) -> np.ndarray:
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False
    )
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()


def enhance(gray: np.ndarray) -> np.ndarray:
    """Pus/soluk tarama için: arka plan düzleştir -> CLAHE -> unsharp. Binarize ETMEZ."""
    import cv2

    small = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, 31)
    bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    flat = cv2.divide(gray, bg, scale=255)
    flat = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(flat)
    blur = cv2.GaussianBlur(flat, (0, 0), 2.0)
    return cv2.addWeighted(flat, 1.6, blur, -0.6, 0)


def _score(res) -> float:
    return sum(float(c) * len(t.strip()) for _, t, c in res if c >= 0.30)


def group_lines(res, zoom: float, tag: str = "") -> List[dict]:
    """EasyOCR kutularını satırlara grupla (koordinat: PDF point). Düşük güveni silme, işaretle."""
    boxes = []
    for pts, txt, conf in res:
        txt = txt.strip()
        if not txt or conf < MIN_KEEP:
            continue
        xs = [float(p[0]) / zoom for p in pts]
        ys = [float(p[1]) / zoom for p in pts]
        boxes.append({"text": txt, "conf": float(conf),
                      "x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys)})
    for b in boxes:
        b["yc"] = (b["y0"] + b["y1"]) / 2.0
        b["h"] = b["y1"] - b["y0"]
    boxes.sort(key=lambda b: (b["yc"], b["x0"]))

    rows: List[List[dict]] = []
    for b in boxes:
        if rows:
            ref = sum(x["yc"] for x in rows[-1]) / len(rows[-1])
            if abs(b["yc"] - ref) <= max(7.0, b["h"] * 0.55):
                rows[-1].append(b)
                continue
        rows.append([b])

    lines: List[dict] = []
    for row in rows:
        row.sort(key=lambda x: x["x0"])
        text = " ".join(x["text"] for x in row).strip()
        if not text or _PAGE_NUM.fullmatch(text):
            continue
        tot = sum(len(x["text"]) for x in row)
        conf = sum(x["conf"] * len(x["text"]) for x in row) / max(tot, 1)
        warn = ""
        if conf < LOW_CONF:
            warn = f"Düşük OCR güveni (%{conf * 100:.0f}) — PDF'ten doğrula"
        elif re.search(r"\d", text) and conf < NUM_CONF:
            warn = f"Sayı/birim içeriyor, güven %{conf * 100:.0f} — doğrula"
        lines.append({
            "text": text,
            "bbox": [min(x["x0"] for x in row), min(x["y0"] for x in row),
                     max(x["x1"] for x in row), max(x["y1"] for x in row)],
            "conf": round(conf, 3),
            "visual_warning": warn,
            "trace": [f"IMAGE-ONLY[{tag}]: güven %{conf * 100:.0f}"],
        })
    return lines


def cut_footer(lines: List[dict]) -> Tuple[List[dict], bool]:
    """'Ruhsat sahibi' / 'Üretim yeri' bloğunu bulanık eşleşmeyle bul ve oradan kes."""
    for i, ln in enumerate(lines):
        head = " ".join(re.sub(r"[^a-z0-9 ]+", "", _skel(ln["text"])).split()[:2])
        if len(head) >= 8 and any(
            difflib.SequenceMatcher(None, head, k).ratio() >= FOOTER_SIM for k in FOOTER_KEYS
        ):
            return lines[:i], True
    return lines, False


def ocr_image_page_v2(
    page: pymupdf.Page, reader, variants=None, cut_footer_lines: bool = True
) -> Tuple[List[dict], bool]:
    """(satırlar, cutoff_hit) döndürür. Satır formatı eski fonksiyonla uyumlu (+conf, +visual_warning)."""
    if reader is None:
        return [], False
    variants = variants or VARIANTS[:2]
    best = None
    for name, dpi, enh, kw in variants:
        try:
            zoom = dpi / 72.0
            img = _render(page, zoom)
            if enh:
                img = enhance(img)
            res = reader.readtext(img, detail=1, paragraph=False, **kw)
        except Exception as exc:  # sessizce yutma
            print(f"⚠️ görüntü sayfası OCR hatası ({name}): {exc!r}", file=sys.stderr)
            continue
        sc = _score(res)
        if best is None or sc > best[0]:
            best = (sc, name, zoom, res)
    if best is None:
        return [], False
    _, name, zoom, res = best
    lines = group_lines(res, zoom, name)
    return cut_footer(lines) if cut_footer_lines else (lines, False)


# ----------------------------------------------------------------------------
# TEŞHİS
# ----------------------------------------------------------------------------
def _norm_strict(s: str) -> str:
    return " ".join(s.replace("İ", "i").replace("I", "ı").lower().split())


def _norm_loose(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _skel(s))


def _sim(a: str, b: str, fn) -> float:
    return difflib.SequenceMatcher(None, fn(a), fn(b), autojunk=False).ratio() * 100.0


def diagnose(pdf_path: str, pno: int, out_dir: str, truth_path: str = "") -> None:
    import cv2
    import easyocr

    use_gpu = False
    try:
        import torch
        use_gpu = torch.cuda.is_available()
    except Exception:
        pass
    reader = easyocr.Reader(["tr"], gpu=use_gpu, verbose=False)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(pdf_path).stem
    truth = Path(truth_path).read_text(encoding="utf-8") if truth_path else ""

    with pymupdf.open(pdf_path) as doc:
        page = doc[pno - 1]

        print("\n== 1) Sayfa içeriği ==")
        layer = page.get_text("text").strip()
        print(f"gömülü metin katmanı: {len(layer)} karakter" + ("" if layer else "  (YOK -> saf görüntü)"))
        if layer:
            print(f"  ilk 150 karakter: {layer[:150]!r}")
        imgs = page.get_images(full=True)
        print(f"gömülü resim sayısı: {len(imgs)}")
        eff_max = 0.0
        for im in imgs:
            eff = im[2] / (page.rect.width / 72.0)
            eff_max = max(eff_max, eff)
            print(f"  xref={im[0]}  {im[2]}x{im[3]} px  ≈ {eff:.0f} DPI")
        if imgs and eff_max < 200:
            print("  -> Kaynak tarama düşük çözünürlüklü: 300 DPI'a büyütmek yeni bilgi eklemez; "
                  "kazanç ön işleme + motor seçiminden gelir.")

        print("\n== 2) EasyOCR varyantları ==")
        print(f"{'varyant':16s} {'kutu':>5s} {'>=0.35':>7s} {'ort.güven':>10s} {'karakter':>9s} {'süre':>6s}")
        for name, dpi, enh, kw in VARIANTS:
            zoom = dpi / 72.0
            img = _render(page, zoom)
            if enh:
                img = enhance(img)
            t0 = time.perf_counter()
            res = reader.readtext(img, detail=1, paragraph=False, **kw)
            dt = time.perf_counter() - t0
            confs = [float(c) for _, _, c in res]
            n35 = sum(1 for c in confs if c >= 0.35)
            mean = sum(confs) / len(confs) if confs else 0.0
            chars = sum(len(t) for _, t, _ in res)
            print(f"{name:16s} {len(res):5d} {n35:7d} {mean:10.2f} {chars:9d} {dt:5.1f}s")

            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for pts, _, c in res:
                col = (0, 170, 0) if c >= 0.6 else ((0, 140, 255) if c >= 0.35 else (0, 0, 220))
                cv2.polylines(vis, [np.array(pts, dtype=np.int32)], True, col, 2)
            png = out / f"{stem}_p{pno}_{name}.png"
            cv2.imwrite(str(png), vis)

            text = "\n".join(l["text"] for l in group_lines(res, zoom, name))
            (out / f"{stem}_p{pno}_{name}.txt").write_text(text, encoding="utf-8")
            if truth:
                print(f"{'':16s} doğruya benzerlik: sıkı %{_sim(text, truth, _norm_strict):.1f} | "
                      f"gevşek(aksan/boşluk yok) %{_sim(text, truth, _norm_loose):.1f}")

        print("\n== 3) Tesseract (varsa) ==")
        if shutil.which("tesseract"):
            try:
                import pytesseract
                from PIL import Image

                img = enhance(_render(page, 300 / 72.0))
                pil = Image.fromarray(img)
                text = pytesseract.image_to_string(pil, lang="tur", config="--oem 1 --psm 4")
                data = pytesseract.image_to_data(
                    pil, lang="tur", config="--oem 1 --psm 4", output_type=pytesseract.Output.DICT
                )
                confs = [float(c) for c in data["conf"] if float(c) >= 0]
                mean = sum(confs) / len(confs) if confs else 0.0
                print(f"tesseract tur  kelime={len(confs)}  ort.güven={mean:.0f}  karakter={len(text.strip())}")
                (out / f"{stem}_p{pno}_tesseract.txt").write_text(text, encoding="utf-8")
                if truth:
                    print(f"{'':16s} doğruya benzerlik: sıkı %{_sim(text, truth, _norm_strict):.1f} | "
                          f"gevşek %{_sim(text, truth, _norm_loose):.1f}")
            except Exception as exc:
                print(f"Tesseract çalışmadı: {exc!r}")
        else:
            print("tesseract kurulu değil (apt-get install tesseract-ocr tesseract-ocr-tur ; pip install pytesseract)")

    print(f"\nÇıktılar: {out.resolve()}  (PNG'lerde yeşil >=0.6, turuncu 0.35-0.6, kırmızı <0.35)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Saf görüntü sayfası OCR teşhisi")
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--out", default="ocr_debug")
    ap.add_argument("--truth", default="", help="Sayfanın doğru metni (txt) — benzerlik hesaplar")
    a = ap.parse_args()
    diagnose(a.pdf, a.page, a.out, a.truth)


if __name__ == "__main__":
    main()