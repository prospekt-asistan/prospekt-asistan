#!/usr/bin/env python3
"""
TİTCK Hibrit VLM (Qwen2.5-VL-7B) + Deterministik Şahit Freni (PP-OCRv6 Medium)
Kullanım 1 — Grup 2 (L4 GPU):
  python vlm_batch_ocr.py --kt-dir /content/vlm_r2_kt --out-dir .../ocr_cleaned --targets .../vlm_round2_targets.json

Kullanım 2 — Tek bozuk/ters sayfa onarımı (örn. NEOFLEKS S.2):
  python vlm_batch_ocr.py --fix-page 1b5c925545091.pdf:2 --kt-dir /content/vlm_kt --out-dir .../ocr_cleaned --targets .../vlm_targets.json

Kullanım 3 — Mevcut VLM belgelerini PP-OCRv6 şahitle denetleme:
  python vlm_batch_ocr.py --audit-existing --kt-dir /content/vlm_kt --out-dir .../ocr_cleaned --targets .../vlm_targets.json
"""

from __future__ import annotations

import argparse
import difflib
import gc
import inspect
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import docling_ocr as core
import batch_ocr_runner as runner

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

VLM_PROMPT = (
    "Bu bir resmi Türkçe ilaç Kullanma Talimatı sayfasıdır. "
    "Sayfadaki TÜM metni okuma sırasına göre, hiçbir kelimeyi özetlemeden, değiştirmeden veya yorum eklemeden "
    "birebir Türkçe transkribe et. Olumsuzluk eklerini (-ma/-me, değildir, oluşturmaz, geçmeyen, bulaşmaması) "
    "ve sayıları/dozları kesinlikle aynen koru. Tabloları Markdown tablosu (| ... |) olarak çıkar ve birleşik "
    "hücreleri her satıra ayrı yaz. Her başlığı ayrı satıra yaz; Markdown resim kodu (![...]) ve sayfa numarası (1/8, - 1 -) yazma."
)

VLM_FALLBACK_PROMPT = "Bu sayfadaki tüm Türkçe metni eksiksiz, değiştirmeden ve satır satır aynen yaz."

SUB_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
TR_MAP = str.maketrans("çğıöşüâîûșțéèàáäñ", "cgiosuaiusteeaaan")

RE_MD_IMG = re.compile(r"!\[.*?\]\(.*?\)", re.IGNORECASE)
RE_DASH_PNUM = re.compile(r"^(?:[-–—•*]\s*\d{1,3}\s*[-–—]|[-–—]\s*\d{1,3}|\d{1,2}\s*[/|]\s*\d{1,2})$")
RE_LOOP = re.compile(r"(\b\w+(?:\s+\w+){2,20}\b)(?:\s+\1){2,}")
RE_PROMPT_ECHO = re.compile(
    r"resmi\s+türkçe\s+ilaç\s+kullanma\s+talimatı\s+sayfasıdır|hiçbir\s+kelimeyi\s+özetlemeden|okuma\s+sırasına\s+göre.{0,45}transkribe",
    re.IGNORECASE,
)

NEG_WORD = re.compile(
    r"^(?:degil\w*|yok\w*|asla|hic|olmadan)$|"
    r"(?:mama|meme)\w*$|"
    r"(?:maz|mez|mayan|meyen|mayiniz|meyiniz|mayin|meyin|mamali|memeli|madik|medik|madigi|medigi|maksizin|meksizin)$"
)
NEG_SAFE_CHECK = re.compile(r"may[ıi]n|meyin|mamal[ıi]|memeli|mema|mama", re.IGNORECASE)
RE_NEG_ROOT = re.compile(r"may|mey|mam|mem|degil|yok", re.IGNORECASE)

CRITICAL_CONTRAST_PAIRS = {
    frozenset(("ac", "tok")),
    frozenset(("once", "sonra")),
    frozenset(("karina", "karnina")),
    frozenset(("yetersizligi", "yetmezligi")),
    frozenset(("yetersizlik", "yetmezlik")),
    frozenset(("artirir", "azaltir")),
    frozenset(("arttirir", "azaltir")),
    frozenset(("yuksek", "dusuk")),
    frozenset(("sabah", "aksam")),
    frozenset(("var", "yok")),
    frozenset(("maddi", "madde")),
    frozenset(("suyunu", "suyuna")),
    frozenset(("doktorumuz", "doktorunuz")),
    frozenset(("ilacimizin", "ilacinizin")),
    frozenset(("yasim", "yasin")),
}

def count_words(lines_or_text) -> int:
    txt = "\n".join(lines_or_text) if isinstance(lines_or_text, list) else str(lines_or_text)
    return len(re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", txt))

def skel(s: str) -> str:
    s = (
        s.translate(SUB_MAP)
        .replace("İ", "i")
        .replace("I", "ı")
        .replace("É", "e")
        .replace("Ș", "s")
        .replace("Ț", "t")
        .lower()
    )
    return s.translate(TR_MAP)


def has_neg(words_sk: List[str]) -> List[str]:
    return [w for w in words_sk if NEG_WORD.search(w)]


def is_cover_page(lines: List[str]) -> bool:
    if not lines or len(lines) > 5:
        return False
    sk = core.ascii_skeleton(" ".join(lines))
    return len(sk.split()) <= 12 and "etkin madde" not in sk and "onerilen kullanma" in sk


def has_repetition_loop(lines: List[str]) -> bool:
    for ln in lines:
        norm = re.sub(r"[^\w]+", " ", core.tr_lower(ln)).strip()
        if len(norm) > 120 and RE_LOOP.search(norm):
            return True
    return False


def split_fused_headings(lines: List[str]) -> List[str]:
    out: List[str] = []
    for ln in lines:
        s = re.sub(r"\b(KULLANMAYINIZ|DİKKATLİ\s+KULLANINIZ)\s+(Eğer\b|Hamilelik\b|Emzirme\b|•)", r"\1\n\2", ln)
        s = re.sub(
            r"^(Hamilelik|Emzirme|Araç\s+ve\s+makine\s+kullanımı)\s+(İlacı\b|İlaç\b|Bebeğinizi\b|Hamile\b|Bu\s+ilaç\b)",
            r"\1\n\2",
            s,
        )
        for part in s.splitlines():
            part = part.strip()
            if part:
                out.append(part)
    return out


def filter_and_cutoff_lines(raw_text: str) -> Tuple[List[str], bool]:
    """Sayfa no (- 5 -, 1/8), EBYS, alt indis, Markdown resim artığı, TÜFAM ve Ruhsat Sahibi/Üretim Yeri kesimi."""
    raw_lines = []
    for ln in raw_text.splitlines():
        ln = RE_MD_IMG.sub("", ln).translate(SUB_MAP).strip()
        if ln:
            raw_lines.append(ln)

    raw_lines = split_fused_headings(raw_lines)
    kept: List[str] = []
    cutoff_hit = False
    in_tufam = False
    tufam_skipped = 0

    for idx, ln in enumerate(raw_lines):
        # Sayfa numarası filtreleri (- -> • dönüşümünden ÖNCE!)
        if core.RE_PAGE_NUM_NOISE.fullmatch(ln) or RE_DASH_PNUM.fullmatch(ln):
            continue
        norm_l = core.ascii_skeleton(ln)
        if core.RE_EBYS.search(norm_l):
            continue

        if re.match(r"^[-*]\s+", ln):
            ln = "• " + ln[2:].lstrip()

        two_norm = norm_l + (" " + core.ascii_skeleton(raw_lines[idx + 1]) if idx + 1 < len(raw_lines) else "")
        if core.RE_HEALTH_STAFF_CUTOFF.search(norm_l) or core.RE_HEALTH_STAFF_CUTOFF.search(two_norm):
            cutoff_hit = True
            break

        if re.search(
            r"yan\s+etkileri\w*\s+raporlanmas|tufam|tit[ce]k\.gov\.tr|0\s*800\s*314\s*00\s*08|farmakovijilans",
            norm_l,
        ):
            in_tufam = True
            tufam_skipped = 0
            continue
        if in_tufam:
            clean_sk = re.sub(r"^[\s#*•\-–—]+", "", norm_l)
            is_sec5_head = (
                (re.match(r"^5\s*[.):\-]?\s*", clean_sk) and ("sakla" in clean_sk or "yklan" in clean_sk or "muhafaza" in clean_sk))
                or (len(clean_sk) <= 65 and re.search(r"saklanmas\w*\b|saklama\s+kosul", clean_sk))
            )
            is_sec5_body = bool(re.search(
                r"cocuklarin\s+goremeyecegi|oda\s+sicakliginda|buzdolabinda\s+sakla|son\s+kullanma\s+tarihiyle",
                clean_sk,
            ))
            if is_sec5_head or is_sec5_body or tufam_skipped >= 8:
                in_tufam = False
            elif core.RE_FOOTER_START.search(norm_l) or re.match(r"^(?:ruhsat\s+sahibi|uretim\s+yeri)\b", norm_l):
                cutoff_hit = True
                break
            else:
                tufam_skipped += 1
                continue

        if core.RE_FOOTER_START.search(norm_l) or re.match(r"^(?:ruhsat\s+sahibi|uretim\s+yeri)\b", norm_l):
            cutoff_hit = True
            break

        kept.append(ln)

    return kept, cutoff_hit


def _match_case(orig: str, fixed: str) -> str:
    if orig.isupper():
        return core.tr_upper(fixed)
    if orig[0].isupper():
        return core.tr_capitalize(fixed)
    return fixed


def safe_post_vlm_line(
    line: str,
    engine: core.UnifiedMedicalOcrEngine,
    brand_upper: str,
    safe_typos: Optional[Dict[str, str]] = None,
) -> Tuple[str, str]:
    """Sıfır riskli hafif temizlik: sayı, birim ve olumsuzluk içeren kelimelere ASLA otomatik dokunmaz."""
    warn_msgs: List[str] = []
    tokens = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+|[^a-zA-ZçğıöşüÇĞİÖŞÜ]+", line)

    for i, tok in enumerate(tokens):
        if not tok.isalpha() or len(tok) < 3:
            continue
        w_low = core.tr_lower(tok)
        if core.ascii_skeleton(tok) == core.ascii_skeleton(brand_upper) or engine.is_morphologically_valid(w_low):
            continue

        if NEG_SAFE_CHECK.search(w_low):
            warn_msgs.append(f"🟡 Olumsuzluk yazımı kontrol et: '{tok}'")
            continue

        if safe_typos and w_low in safe_typos:
            tokens[i] = _match_case(tok, safe_typos[w_low])
            continue

        ak = core.ascii_skeleton(w_low)
        if ak in engine.ascii_index:
            same_len = [c for c in engine.ascii_index[ak] if len(c) == len(w_low)]
            if same_len and engine.word_freq[same_len[0]] >= 10:
                tokens[i] = _match_case(tok, same_len[0])

    out = "".join(tokens)
    out = re.sub(r"\s+:", ":", out)
    out = re.sub(r"Bu\s+Kullanma\s+Talimat[ıi]nd[ae]\s*:", "Bu Kullanma Talimatında:", out, flags=re.IGNORECASE)
    return out, " | ".join(warn_msgs)


def extract_clean_numbers(tokens_raw: List[str], brand_nums: set) -> List[str]:
    nums = []
    for t in tokens_raw:
        t = t.translate(SUB_MAP)
        if re.search(r"[A-Za-z]", t) and re.search(r"\d", t):
            d_only = re.findall(r"\d+", t)
            if any(d in brand_nums for d in d_only):
                continue
        for m in re.findall(r"\d+(?:[.,]\d+)?", t):
            nums.append(m.replace(",", "."))
    return nums


def align_page_witness(
    vlm_lines: List[str],
    witness_lines: List[str],
    page_warnings: List[str],
    engine: core.UnifiedMedicalOcrEngine,
    display_name: str,
    brand_upper: str = "",
    cutoff_hit: bool = False,
) -> Tuple[int, int]:
    brand_nums = set(re.findall(r"\d+", display_name))
    brand_sk = skel(brand_upper) if brand_upper else ""
    tok_pat = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüȘȚÉé0-9₀-₉]+(?:[.,]\d+)?")

    v_items: List[Tuple[int, str, str]] = []
    for li, ln in enumerate(vlm_lines):
        for m in tok_pat.finditer(ln):
            raw = m.group(0)
            v_items.append((li, raw, skel(raw)))

    w_raw: List[str] = []
    w_sk: List[str] = []
    for ln in witness_lines:
        for m in tok_pat.finditer(ln):
            raw = m.group(0)
            w_raw.append(raw)
            w_sk.append(skel(raw))

    if not v_items or not w_sk:
        return 0, 0

    v_sk = [x[2] for x in v_items]
    opcodes = difflib.SequenceMatcher(None, v_sk, w_sk, autojunk=False).get_opcodes()

    red_cnt = 0
    yellow_cnt = 0

    def add_warn(line_idx: int, msg: str):
        if 0 <= line_idx < len(page_warnings):
            if msg not in page_warnings[line_idx]:
                page_warnings[line_idx] = f"{page_warnings[line_idx]} | {msg}".strip(" |")

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue

        target_li = v_items[min(i1, len(v_items) - 1)][0] if i1 < len(v_items) else v_items[-1][0]
        if tag == "insert" and i1 > 0:
            target_li = v_items[i1 - 1][0]

        v_seg_raw = [v_items[k][1] for k in range(i1, i2)]
        v_seg_sk = v_sk[i1:i2]
        w_seg_raw = w_raw[j1:j2]
        w_seg_sk = w_sk[j1:j2]

        if len(v_seg_sk) > 35 or len(w_seg_sk) > 35:
            add_warn(
                target_li,
                f"🔴 KAYIP/FAZLA BLOK | VLM: {len(v_seg_sk)} kel. ↔ PP-OCRv6: {len(w_seg_sk)} kel. — PDF'ten kontrol et",
            )
            red_cnt += 1
            continue

        v_txt = " ".join(v_seg_raw) or "∅"
        w_txt = " ".join(w_seg_raw) or "∅"

        # 1) 🔴 NEGASYON KİLİDİ
        v_neg = has_neg(v_seg_sk)
        w_neg = has_neg(w_seg_sk)
        if bool(v_neg) != bool(w_neg):
            # Sahte negasyon koruması: kullanmayın ↔ kullanmayıız (ikisi de olumsuz köklü & yüksek benzerlikli)
            if (
                len(v_seg_sk) == 1
                and len(w_seg_sk) == 1
                and RE_NEG_ROOT.search(v_seg_sk[0])
                and RE_NEG_ROOT.search(w_seg_sk[0])
                and difflib.SequenceMatcher(None, v_seg_sk[0], w_seg_sk[0]).ratio() >= 0.78
            ):
                continue
            add_warn(target_li, f"🔴 NEGASYON | VLM: '{v_txt}' ↔ PP-OCRv6: '{w_txt}'")
            red_cnt += 1
            continue

        # 2) 🔴 SAYI / DOZ KİLİDİ
        is_brand_code_seg = any(
            re.search(r"[A-Za-z]", t) and any(d in brand_nums for d in re.findall(r"\d+", t.translate(SUB_MAP)))
            for t in v_seg_raw
        )
        if not is_brand_code_seg:
            v_nums = extract_clean_numbers(v_seg_raw, brand_nums)
            w_nums = extract_clean_numbers(w_seg_raw, brand_nums)
            if (v_nums or w_nums) and v_nums != w_nums:
                bare_sec = (
                    (not v_nums and len(w_nums) == 1 and w_nums[0] in ("1", "2", "3", "4", "5") and len(w_seg_raw) <= 2)
                    or (not w_nums and len(v_nums) == 1 and v_nums[0] in ("1", "2", "3", "4", "5") and len(v_seg_raw) <= 2)
                )
                if not bare_sec:
                    add_warn(target_li, f"🔴 SAYI/DOZ | VLM: '{v_txt}' ↔ PP-OCRv6: '{w_txt}'")
                    red_cnt += 1
                    continue

        # 3) 🔴 TERİM/ANLAM veya 🟡 YAZIM FARKI
        if tag == "replace" and 1 <= len(v_seg_sk) <= 4 and 1 <= len(w_seg_sk) <= 4:
            v_joined = " ".join(v_seg_sk)
            w_joined = " ".join(w_seg_sk)
            if v_joined != w_joined and v_joined != brand_sk and w_joined != brand_sk:
                is_contrast = (
                    len(v_seg_sk) == 1
                    and len(w_seg_sk) == 1
                    and frozenset((v_seg_sk[0], w_seg_sk[0])) in CRITICAL_CONTRAST_PAIRS
                )
                if is_contrast:
                    add_warn(target_li, f"🔴 TERİM/ANLAM | VLM: '{v_txt}' ↔ PP-OCRv6: '{w_txt}'")
                    red_cnt += 1
                    continue

                if len(v_seg_raw) == 1 and len(w_seg_raw) == 1:
                    vw, ww = v_seg_raw[0], w_seg_raw[0]
                    if vw.isalpha() and ww.isalpha() and len(vw) >= 4 and len(ww) >= 4:
                        v_ok = engine.is_morphologically_valid(core.tr_lower(vw))
                        w_ok = engine.is_morphologically_valid(core.tr_lower(ww))
                        if (not v_ok) and w_ok:
                            add_warn(target_li, f"🟡 YAZIM | VLM: '{vw}' ↔ PP-OCRv6: '{ww}'")
                            yellow_cnt += 1
                            continue

                sim = difflib.SequenceMatcher(None, v_joined, w_joined).ratio()
                w_alpha_ok = any(w.isalpha() and len(w) >= 4 for w in w_seg_raw)
                v_alpha_ok = any(w.isalpha() and len(w) >= 4 for w in v_seg_raw)
                if sim < 0.62 and w_alpha_ok and v_alpha_ok:
                    add_warn(target_li, f"🔴 TERİM/ANLAM | VLM: '{v_txt}' ↔ PP-OCRv6: '{w_txt}'")
                    red_cnt += 1
                    continue

        # 4) 🟡 ATLANAN METİN
        if tag == "insert" and len(w_seg_sk) >= 3:
            real_words = sum(
                1 for w in w_seg_raw
                if w.isalpha() and len(w) >= 3 and engine.is_morphologically_valid(core.tr_lower(w))
            )
            if real_words >= 3:
                snippet = " ".join(w_seg_raw[:14])
                add_warn(target_li, f"🟡 ATLANAN METİN | PP-OCRv6: '{snippet}'")
                yellow_cnt += 1

    return red_cnt, yellow_cnt


def init_paddle_witness():
    from paddleocr import PaddleOCR

    sig_params = inspect.signature(PaddleOCR.__init__).parameters
    kwargs = {"lang": "tr", "enable_mkldnn": False}
    if "use_doc_orientation_classify" in sig_params:
        kwargs.update({
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        })
    elif "use_angle_cls" in sig_params:
        kwargs["use_angle_cls"] = False
    print("🚀 Şahit motor yükleniyor: PP-OCRv6 Medium (lang='tr')...", flush=True)
    return PaddleOCR(**kwargs)


def clean_paddle_line(s: str) -> str:
    s = s.translate(SUB_MAP)
    s = re.sub(r"(\d\.)\((\d{3})\b", r"\1\2", s)
    s = re.sub(r"(\d[\d.,]+)\s*1U\b", r"\1 IU", s)
    s = re.sub(r"\b1U(?=/|\b)", "IU", s)
    return s.strip()


def run_paddle_witness(page: pymupdf.Page, ocr, rotate_deg: int = 0) -> List[str]:
    tmp_img = Path(tempfile.gettempdir()) / "_pp_witness_page.png"
    pix = page.get_pixmap(matrix=pymupdf.Matrix(300.0 / 72.0, 300.0 / 72.0), alpha=False)
    if rotate_deg:
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).rotate(rotate_deg, expand=True)
        img.save(str(tmp_img))
    else:
        pix.save(str(tmp_img))

    raw_lines: List[str] = []
    if hasattr(ocr, "predict"):
        res = ocr.predict(str(tmp_img))
        for r in res:
            if isinstance(r, dict) and "rec_texts" in r:
                raw_lines.extend(r["rec_texts"])
            elif hasattr(r, "json") and isinstance(r.json, dict):
                raw_lines.extend(r.json.get("res", {}).get("rec_texts", []))
    else:
        res = ocr.ocr(str(tmp_img), cls=False)
        if res and res[0]:
            raw_lines = [str(item[1][0]) for item in res[0] if item and item[1][0]]

    cleaned = [clean_paddle_line(str(x)) for x in raw_lines if str(x).strip()]
    w_lines, _ = filter_and_cutoff_lines("\n".join(cleaned))
    return w_lines


def extract_embedded_pdf_lines(page: pymupdf.Page) -> List[str]:
    try:
        raw_lines, _ = core.extract_ordered_clean_page_lines(page)
        return [x["text"] for x in raw_lines if x.get("text", "").strip()]
    except Exception:
        return []


def load_vlm():
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = vram_gb >= 20.0
    print(f"🚀 GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) -> {'TAM bfloat16' if use_bf16 else '4-bit'}", flush=True)

    if use_bf16:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    else:
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, quantization_config=bnb_cfg, device_map="auto")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        size={"shortest_edge": 256 * 28 * 28, "longest_edge": 1536 * 28 * 28},
    )
    return model, processor, use_bf16


def run_vlm_on_image(model, processor, img: Image.Image, use_bf16: bool, prompt: str = VLM_PROMPT) -> str:
    import torch
    from qwen_vl_utils import process_vision_info

    messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_in], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
    ).to("cuda")

    with torch.inference_mode():
        if use_bf16:
            out_ids = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_ids = model.generate(**inputs, max_new_tokens=2048, do_sample=False)

    gen_ids = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
    text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    del inputs, out_ids, image_inputs

    if prompt == VLM_PROMPT and RE_PROMPT_ECHO.search(text):
        print("   ⚠️ Prompt yankısı -> Kısa prompt ile yeniden deneniyor...", flush=True)
        return run_vlm_on_image(model, processor, img, use_bf16, prompt=VLM_FALLBACK_PROMPT)
    return text


def run_vlm_page_smart(
    model,
    processor,
    page: pymupdf.Page,
    use_bf16: bool,
    engine: core.UnifiedMedicalOcrEngine,
    brand_upper: str,
) -> Tuple[List[str], bool, int, int]:
    """Önce 0° okur; sadece döngü veya < %55 Türkçe skor çıkarsa 180°/90°/270° döndürüp düzeltir."""
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
    base_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    qwen_raw = run_vlm_on_image(model, processor, base_img, use_bf16)
    raw_wc0 = count_words(RE_MD_IMG.sub("", qwen_raw))
    lines0, cut0 = filter_and_cutoff_lines(qwen_raw)
    wc0 = count_words(lines0)
    wb0, _ = core.compute_estimated_quality(lines0, engine, brand_upper) if lines0 else (100.0, 100.0)
    loop0 = has_repetition_loop(lines0)

    if (not loop0) and (wc0 < 15 or wb0 >= 55.0):
        return lines0, cut0, 0, raw_wc0

    print(f"   🔄 Ters/bozuk sayfa şüphesi (skor:%{wb0:.1f}, döngü:{loop0}) -> Yön taranıyor...", flush=True)
    best = (not loop0, wb0, lines0, cut0, 0, raw_wc0)

    for deg in (180, 90, 270):
        rot_img = base_img.rotate(deg, expand=True)
        raw_r = run_vlm_on_image(model, processor, rot_img, use_bf16)
        raw_wcr = count_words(RE_MD_IMG.sub("", raw_r))
        lines_r, cut_r = filter_and_cutoff_lines(raw_r)
        if not lines_r:
            continue
        wb_r, _ = core.compute_estimated_quality(lines_r, engine, brand_upper)
        loop_r = has_repetition_loop(lines_r)
        cand = (not loop_r, wb_r, lines_r, cut_r, deg, raw_wcr)
        if (cand[0], cand[1]) > (best[0], best[1]):
            best = cand
        if (not loop_r) and wb_r >= 82.0:
            break

    print(f"   ✅ Seçilen açı: {best[4]}° (skor: %{best[1]:.1f})", flush=True)
    return best[2], best[3], best[4], best[5]


def process_single_page_payload(
    page: pymupdf.Page,
    model,
    processor,
    use_bf16: bool,
    paddle_ocr,
    engine: core.UnifiedMedicalOcrEngine,
    display_name: str,
    brand_upper: str,
    safe_typos: Dict[str, str],
) -> Tuple[Optional[dict], bool, int, int, float]:
    before_lines, cutoff_hit, rot_deg, vlm_raw_wc = run_vlm_page_smart(
        model, processor, page, use_bf16, engine, brand_upper
    )
    if not before_lines:
        return None, cutoff_hit, 0, 0, 0.0

    after_lines, page_warnings = [], []
    for ln in before_lines:
        clean_ln, w_msg = safe_post_vlm_line(ln, engine, brand_upper, safe_typos=safe_typos)
        after_lines.append(clean_ln)
        page_warnings.append(w_msg)

    w_lines = run_paddle_witness(page, paddle_ocr, rotate_deg=rot_deg)
    emb_lines = extract_embedded_pdf_lines(page)
    r_cnt, y_cnt = align_page_witness(
        after_lines,
        w_lines,
        page_warnings,
        engine,
        display_name,
        brand_upper=brand_upper,
        cutoff_hit=cutoff_hit,
    )

    after_wc = count_words(after_lines)
    witness_wc = count_words(w_lines)
    cov_pct = round((after_wc / witness_wc) * 100.0, 1) if witness_wc > 0 else 100.0

    # Sayfa kelime kapsama alarmları (sessiz kesim / eksik sayfa sonu / döngü kilidi)
    cov_msg = ""
    if witness_wc >= 25 and (cov_pct < 88.0 or (witness_wc - after_wc) >= 20):
        cov_msg = f"🔴 KELİME KAYBI | Son: {after_wc} kel. ↔ PP-OCRv6: {witness_wc} kel. (%{cov_pct})"
    elif witness_wc >= 25 and cov_pct > 122.0 and (after_wc - witness_wc) >= 25:
        cov_msg = f"🔴 FAZLA METİN | Son: {after_wc} kel. ↔ PP-OCRv6: {witness_wc} kel. (%{cov_pct})"
    elif (not cutoff_hit) and (vlm_raw_wc - after_wc) >= 25:
        cov_msg = f"🔴 FİLTRE KAYBI | VLM Ham: {vlm_raw_wc} kel. → Son: {after_wc} kel."

    if cov_msg and page_warnings:
        page_warnings[-1] = f"{page_warnings[-1]} | {cov_msg}".strip(" |")
        r_cnt += 1

    wb, cb = core.compute_estimated_quality(before_lines, engine, brand_upper)
    wa, ca = core.compute_estimated_quality(after_lines, engine, brand_upper)
    rep_c = sum(1 for b, a in zip(before_lines, after_lines) if b != a)
    w_cnt = sum(1 for w in page_warnings if w)

    payload = {
        "before_lines": before_lines,
        "after_lines": after_lines,
        "witness_lines": w_lines,
        "embedded_lines": emb_lines,
        "vlm_raw_wc": vlm_raw_wc,
        "after_wc": after_wc,
        "witness_wc": witness_wc,
        "coverage_pct": cov_pct,
        "w_qual_before": round(wb, 1),
        "w_qual_after": round(wa, 1),
        "c_qual_before": round(cb, 1),
        "c_qual_after": round(ca, 1),
        "repaired_lines": rep_c,
        "path_a_hits": 0,
        "path_b_hits": 0,
        "red_alarm_count": r_cnt,
        "visual_warnings": page_warnings,
        "line_traces": [[f"VLM+PP-OCRv6 (rot:{rot_deg}° | kel:{vlm_raw_wc}->{after_wc}/{witness_wc})"] for _ in after_lines],
    }
    return payload, cutoff_hit, r_cnt, w_cnt, wa


def audit_existing_vlm_docs(
    targets: List[dict],
    kt_dir: Path,
    docs_dir: Path,
    index_path: Path,
    engine: core.UnifiedMedicalOcrEngine,
) -> None:
    non_kt = runner.KUB_IN_KT_FILES | runner.ZOMBIE_LETTER_FILES
    index_data: Dict[str, dict] = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}

    work = [it for it in targets if it["filename"] not in non_kt and (kt_dir / it["filename"]).exists()]
    paddle_ocr = init_paddle_witness()
    grand_red, grand_yel = 0, 0
    t0 = time.perf_counter()

    for idx, it in enumerate(work, 1):
        fn = it["filename"]
        dp = docs_dir / f"{Path(fn).stem}.json"
        if not dp.exists():
            continue
        doc_payload = json.loads(dp.read_text(encoding="utf-8"))
        if not str(doc_payload.get("ocr_engine", "")).startswith("Qwen2.5-VL"):
            continue

        display_name = doc_payload.get("drug_name", it.get("drug_name", fn))
        brand_upper = doc_payload.get("brand_upper", "")
        doc_red, doc_yel, doc_warn = 0, 0, 0

        with pymupdf.open(kt_dir / fn) as pdf:
            max_pno = max(int(k) for k in doc_payload["pages"]) if doc_payload.get("pages") else 0
            for pno_str, pinfo in doc_payload.get("pages", {}).items():
                pno = int(pno_str)
                if pno < 1 or pno > len(pdf):
                    continue
                page = pdf[pno - 1]
                after_lines = pinfo.get("after_lines", [])
                page_warnings = ["" for _ in after_lines]

                w_lines = run_paddle_witness(page, paddle_ocr)
                emb_lines = extract_embedded_pdf_lines(page)
                r_cnt, y_cnt = align_page_witness(
                    after_lines, w_lines, page_warnings, engine, display_name,
                    brand_upper=brand_upper, cutoff_hit=(pno == max_pno),
                )

                pinfo["witness_lines"] = w_lines
                pinfo["embedded_lines"] = emb_lines
                pinfo["visual_warnings"] = page_warnings
                pinfo["red_alarm_count"] = r_cnt
                pinfo["line_traces"] = [[f"VLM+PP-OCRv6 | 🔴:{r_cnt} 🟡:{y_cnt}"] for _ in after_lines]
                doc_red += r_cnt
                doc_yel += y_cnt
                doc_warn += sum(1 for w in page_warnings if w)
                grand_red += r_cnt
                grand_yel += y_cnt

        doc_payload["witness_engine"] = "PP-OCRv6-Medium"
        dp.write_text(json.dumps(doc_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if fn in index_data:
            index_data[fn]["warning_count"] = doc_warn
            index_data[fn]["red_alarm_count"] = doc_red
            index_data[fn]["witness_engine"] = "PP-OCRv6-Medium"
        print(f"[{idx:>2}/{len(work)}] {display_name[:38]:<38} | 🔴:{doc_red:>2} 🟡:{doc_yel:>2}", flush=True)

    index_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ DENETİM BİTTİ ({(time.perf_counter()-t0)/60:.1f} dk) | 🔴:{grand_red} 🟡:{grand_yel}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Qwen2.5-VL-7B + PP-OCRv6 Medium Hibrit OCR")
    ap.add_argument("--kt-dir", required=True, help="VLM PDF klasörü")
    ap.add_argument("--out-dir", required=True, help="ocr_cleaned klasörü")
    ap.add_argument("--targets", required=True, help="targets JSON yolu")
    ap.add_argument("--audit-existing", action="store_true", help="Mevcut VLM JSON'larını PP-OCRv6 şahitle denetle")
    ap.add_argument("--fix-page", default="", help="Tek sayfa onarımı: <dosya.pdf>:<sayfa_no>")
    ap.add_argument("--force", action="store_true", help="VLM ile işlenmişleri de yeniden işle")
    args = ap.parse_args()

    kt_dir = Path(args.kt_dir)
    out_dir = Path(args.out_dir)
    docs_dir = out_dir / "docs"
    index_path = out_dir / "batch_index.json"
    docs_dir.mkdir(parents=True, exist_ok=True)

    runner.configure_paths(str(kt_dir), str(out_dir))
    profile_rows = [json.loads(line) for line in open(ROOT / "kt_profil_raporu.jsonl", "r", encoding="utf-8")]
    meta_by_pdf = {
        r["kt_pdf"]: r for r in json.loads((ROOT / "titck_clean_metadata.json").read_text(encoding="utf-8"))
        if r.get("kt_pdf")
    }
    engine = runner.load_or_train_engine(profile_rows)

    typo_path = out_dir / "safe_vlm_typos.json"
    safe_typos = json.loads(typo_path.read_text(encoding="utf-8")) if typo_path.exists() else {}
    if safe_typos:
        print(f"📖 Sıfır riskli yazım sözlüğü yüklendi: {len(safe_typos)} kelime", flush=True)

    targets = json.loads(Path(args.targets).read_text(encoding="utf-8"))

    if args.audit_existing:
        audit_existing_vlm_docs(targets, kt_dir, docs_dir, index_path, engine)
        return

    import torch
    index_data: Dict[str, dict] = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}

    # Tek sayfa onarım modu (örn. NEOFLEKS S.2)
    if args.fix_page:
        model, processor, use_bf16 = load_vlm()
        paddle_ocr = init_paddle_witness()
        for item in [x.strip() for x in args.fix_page.split(",") if x.strip()]:
            fn, pno_s = item.split(":", 1)
            pno = int(pno_s)
            dp = docs_dir / f"{Path(fn).stem}.json"
            if not dp.exists() or not (kt_dir / fn).exists():
                print(f"⚠️ Atlandı (dosya yok): {item}", flush=True)
                continue
            doc_payload = json.loads(dp.read_text(encoding="utf-8"))
            display_name = doc_payload["drug_name"]
            brand_upper = doc_payload.get("brand_upper", "")

            with pymupdf.open(kt_dir / fn) as pdf:
                p_data, _, r_cnt, w_cnt, wa = process_single_page_payload(
                    pdf[pno - 1], model, processor, use_bf16, paddle_ocr, engine, display_name, brand_upper, safe_typos
                )
            if p_data:
                doc_payload["pages"][str(pno)] = p_data
                dp.write_text(json.dumps(doc_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                if fn in index_data:
                    all_w = [w for pi in doc_payload["pages"].values() for w in pi.get("visual_warnings", [])]
                    index_data[fn]["warning_count"] = sum(1 for w in all_w if w)
                    index_data[fn]["red_alarm_count"] = sum(w.count("🔴") for w in all_w)
                print(
                    f"✅ ONARILDI: {display_name[:30]} S.{pno} | "
                    f"Kel: {p_data['vlm_raw_wc']}->{p_data['after_wc']} / Şahit:{p_data['witness_wc']} (%{p_data['coverage_pct']}) | "
                    f"🔴:{r_cnt} 🟡:{w_cnt}",
                    flush=True,
                )
        index_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    non_kt = runner.KUB_IN_KT_FILES | runner.ZOMBIE_LETTER_FILES
    pending = []
    for it in targets:
        fn = it["filename"]
        if fn in non_kt or not (kt_dir / fn).exists():
            continue
        dp = docs_dir / f"{Path(fn).stem}.json"
        if not args.force and dp.exists():
            try:
                if json.loads(dp.read_text(encoding="utf-8")).get("ocr_engine", "").startswith("Qwen2.5-VL"):
                    continue
            except Exception:
                pass
        pending.append(it)

    print("=" * 84, flush=True)
    print(f"🎯 Toplam VLM Hedefi: {len(targets)} PDF | Kalan Kuyruk: {len(pending)} PDF", flush=True)
    print("=" * 84, flush=True)
    if not pending:
        print("✅ Tüm VLM hedefleri zaten tamamlanmış.")
        return

    model, processor, use_bf16 = load_vlm()
    paddle_ocr = init_paddle_witness()
    t_all = time.perf_counter()

    for idx, it in enumerate(pending, 1):
        fn = it["filename"]
        pdf_path = kt_dir / fn
        meta_rec = meta_by_pdf.get(fn, {"name": it.get("drug_name", fn)})
        brand_upper, display_name = runner.infer_brand_and_title(meta_rec, fn)

        t_doc = time.perf_counter()
        doc_payload = {
            "filename": fn,
            "drug_name": display_name,
            "brand_upper": brand_upper,
            "category": it.get("category", "low_quality_ocr"),
            "ocr_engine": "Qwen2.5-VL-7B-bf16" if use_bf16 else "Qwen2.5-VL-7B-4bit",
            "witness_engine": "PP-OCRv6-Medium",
            "pages": {},
            "ambiguous_items": [],
        }

        wa_list = []
        total_warns, total_reds = 0, 0

        with pymupdf.open(pdf_path) as doc:
            for pno in range(1, len(doc) + 1):
                p_data, cutoff_hit, r_cnt, w_cnt, wa = process_single_page_payload(
                    doc[pno - 1], model, processor, use_bf16, paddle_ocr, engine, display_name, brand_upper, safe_typos
                )
                if not p_data:
                    if cutoff_hit:
                        break
                    continue
                if pno == 1 and len(doc) > 1 and is_cover_page(p_data["after_lines"]):
                    continue

                wa_list.append(wa)
                total_warns += w_cnt
                total_reds += r_cnt
                doc_payload["pages"][str(pno)] = p_data
                if cutoff_hit:
                    break

        (docs_dir / f"{Path(fn).stem}.json").write_text(json.dumps(doc_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        avg_wa = round(sum(wa_list) / max(len(wa_list), 1), 1)
        old_score = it.get("avg_w_after", 0.0)

        index_data[fn] = {
            "filename": fn,
            "drug_name": display_name,
            "category": doc_payload["category"],
            "ocr_engine": doc_payload["ocr_engine"],
            "witness_engine": "PP-OCRv6-Medium",
            "page_count": len(doc_payload["pages"]),
            "image_only_pages": it.get("image_only_pages", 0),
            "avg_w_before": old_score,
            "avg_w_after": avg_wa,
            "path_a_hits": 0,
            "path_b_hits": 0,
            "warning_count": total_warns,
            "red_alarm_count": total_reds,
            "ambiguous_count": 0,
        }
        index_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")

        dt = time.perf_counter() - t_doc
        print(
            f"[{idx:>3}/{len(pending)}] {display_name[:34]:<34} | S:{len(doc_payload['pages']):>2} | "
            f"%{old_score:>4.1f} -> %{avg_wa:>5.1f} | 🔴:{total_reds:>2} 🟡:{total_warns:>2} ({dt:.1f}s)",
            flush=True,
        )

        if idx % 5 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n🎉 VLM+PP-OCRv6 PARTİSİ TAMAMLANDI ({(time.perf_counter()-t_all)/60:.1f} dk).", flush=True)


if __name__ == "__main__":
    main()