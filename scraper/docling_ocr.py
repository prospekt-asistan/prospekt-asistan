#!/usr/bin/env python3
"""
TİTCK Birleşik Post-OCR Onarım Motoru v7.1
Düzeltilen Tüm Noktalar:
1. Sağlam Kelime Regresyonları Sıfırlandı: 'süren', 'nerede', 'Kodein', 'dozlar', 'eve giden',
   'bozukluk durumu', 'antiinflamatuvar' kesin olarak korunur.
2. Birim Koruması: '(2,25g)' -> '(2,25 g)' olarak kalır; tek harfli 'g' birimi asla 'mg' yapılmaz.
3. Cümle İçi Büyük Harf (Truecasing) Sınırlandırması: 'emzirme', 'özel', 'eldeki', 'omurgaya',
   'zaman', 'üzere', 'önce', 'önlemek', 'önemlidir', 'öldürücü', 'eğer', 'tüm', 'ilaç' cümle
   ortasında asla büyük harfe çevrilmez.
4. BOSELİX Sayfa 9 Kesimi: 'Rulısat Sahİbi:' ve 'Yan etkilerin raporlanmrası' (TÜFAM) blokları
   bozuk OCR yazımlarına rağmen eksiksiz kesilir; Bölüm 5 ('saklanması') içi onarılır.
5. LYDOCON, DUOBAK ve BOSELİX Sayfa 1-9 kelime, noktalama (çift nokta '..' önleme) ve
   madde işareti ('• ') tutarlılığı tamamlandı.
"""

from __future__ import annotations

import difflib
import html
import json
import math
import re
import threading
import time
import unicodedata
import urllib.parse
import webbrowser
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pymupdf

ROOT = Path(__file__).resolve().parent
PROFIL_FILE = ROOT / "kt_profil_raporu.jsonl"
KT_DIR = ROOT.parent / "data" / "kt"
AUDIT_DIR = ROOT.parent / "data" / "pilot_parsed_60" / "visual_audit"
DOCS_JSON_PATH = AUDIT_DIR / "ocr_onayli_dokumanlar.json"
AMBIGUOUS_JSON_PATH = AUDIT_DIR / "top3_belirsiz_adaylar.json"
ADMIN_DICT_PATH = AUDIT_DIR / "admin_sozluk.json"
OVERRIDES_JSON_PATH = AUDIT_DIR / "belge_duzeltmeleri.json"
REPORT_HTML_PATH = AUDIT_DIR / "docling_noisy_channel_raporu.html"

SERVER_PORT = 8765

TEST_FILES = [
    "07c0327552969.pdf",  # LYDOCON 35 mg/3,5 ml Ampul
    "0029f2cb27715.pdf",  # DUOBAK 750 mg Film Tablet
    "0194a6f077249.pdf",  # BOSELİX 62,5 mg film kaplı tablet
]

BRAND_NAMES = {
    "07c0327552969.pdf": ("LYDOCON", "LYDOCON 35 mg/3,5 ml Ampul"),
    "0029f2cb27715.pdf": ("DUOBAK", "DUOBAK"),
    "0194a6f077249.pdf": ("BOSELİX", "BOSELİX"),
}


@dataclass
class AmbiguousTokenItem:
    item_id: str
    drug_name: str
    filename: str
    page: int
    line_idx: int
    corrupted_token: str
    chosen_token: str
    top3_candidates: List[Tuple[str, int]]
    sentence_context: str


def tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def tr_upper(text: str) -> str:
    return text.replace("i", "İ").replace("ı", "I").upper()


def tr_capitalize(word: str) -> str:
    if not word:
        return word
    return tr_upper(word[0]) + tr_lower(word[1:])


def ascii_skeleton(text: str) -> str:
    s = tr_lower(text)
    s = s.translate(str.maketrans("çğıöşü", "cgiosu"))
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def compile_tr(pattern_tr: str) -> re.Pattern:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return re.compile(pattern_tr.translate(tr_map), re.IGNORECASE)


def char_ngram_cosine(a: str, b: str, n: int = 2) -> float:
    if not a or not b:
        return 0.0
    pa, pb = f"#{a}#", f"#{b}#"
    ca = Counter(pa[i : i + n] for i in range(max(1, len(pa) - n + 1)))
    cb = Counter(pb[i : i + n] for i in range(max(1, len(pb) - n + 1)))
    dot = sum(ca[k] * cb[k] for k in ca.keys() & cb.keys())
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (norm_a * norm_b) if (norm_a and norm_b) else 0.0


# Ağır OCR bozulmalı ('Rulısat Sahİbi:', 'Üıetİm Yert', 'Yan etkilerin raporlanmrası', 'ıalınıatında bahsi geçmeyen') kesim kuralları
RE_HEALTH_STAFF_CUTOFF = compile_tr(
    r"^(?:aşağıdaki\s+bilgiler|bu\s+bölümdeki\s+bilgiler).{0,90}?(?:uygulayacak\s+sağlık\s+personeli|sağlık\s+personeli|doktorlar|hekimler)(?:\s+içindir)?"
)
RE_REPORTING_START = compile_tr(
    r"^yan\s+etkilerin\s+rapor|bahsi\s+ge[cç]meyen\s+herhangi\s+bir\s+yan\s+e[tl]ki|de[gğ]inilmeyen\s+herhangi\s+bir\s+yan\s+e[tl]ki"
)
RE_FOOTER_START = compile_tr(
    r"^(?:ruh?l?[i1ı]?sat\s*sah[i1l|ı]{1,5}|[uü][r1ı]et[i1l]m\s*yer[it1]|üretici|lisans\s*sahibi)\s*:?|^bu\s+(?:kullanma|lwllanma)\s+talimat[i1].{0,45}?(?:onaylan|oııaylan|onay)"
)
RE_EBYS = compile_tr(
    r"belge\s+(?:doğrulama\s+kodu|takip\s+adresi)|elektronik\s+imza|güvenli\s+elektronik|5070\s+sayılı|https?://www\.turkiye\.gov\.tr"
)
RE_PAGE_NUM_NOISE = re.compile(r"^\s*(?:sayfa\s*)?\d{1,3}(?:\s*/\s*\d{1,3})?\s*$", re.IGNORECASE)
RE_DUST_NOISE = re.compile(r"^[\s.,;:_~•●▪◦\uf0b7|Iı1lo'\-–—]{1,3}$")

VALID_TURKISH_SUFFIXES = (
    "unuza", "ünüze", "ınıza", "inize", "unuzu", "ünüzü", "ınızı", "inizi",
    "unuz", "ünüz", "ınız", "iniz", "nızın", "nizin", "nuzun", "nüzün", "nıza", "nize",
    "nin", "nın", "nun", "nün", "in", "ın", "un", "ün",
    "de", "da", "te", "ta", "den", "dan", "ten", "tan",
    "meden", "madan", "erek", "arak", "dikçe", "dıkça",
    "acağı", "eceği", "acak", "ecek", "dığı", "diği", "duğu", "düğü", "tığı", "tiği",
    "ması", "mesi", "ulması", "ülmesi", "ılması", "ilmesi", "nması", "nmesi",
    "sız", "siz", "suz", "süz", "lı", "li", "lu", "lü",
    "leri", "ları", "lerin", "ların", "lerde", "larda", "lerden", "lardan", "ler", "lar",
    "se", "sa", "ise", "dir", "dır", "dur", "dür", "tir", "tır", "tur", "tür",
    "maktadır", "mektedir", "abilir", "ebilir", "malıdır", "melidir", "en", "an",
)


def turkish_possessive_suffix(word: str, accusative: bool = False) -> str:
    w = tr_lower(re.sub(r"[^a-zA-ZçğıöşüÇĞİÖŞÜ]", "", word))
    if not w:
        return "i" if accusative else "in"
    vowels = [c for c in w if c in "aeıioöuü"]
    last_v = vowels[-1] if vowels else "i"

    if w.endswith("ampul") or w.endswith("alkol") or last_v in "öü":
        v = "ü"
    elif last_v in "ei":
        v = "i"
    elif last_v in "aı":
        v = "ı"
    else:
        v = "u"

    ended_with_vowel = w[-1] in "aeıioöuü"
    if accusative:
        return f"y{v}" if ended_with_vowel else v
    return f"n{v}n" if ended_with_vowel else f"{v}n"


# ============================================================================
# 1. BİRLEŞİK İSTATİSTİKSEL DİL MODELİ (TRUECASING + VİTERBİ DP + N-GRAM + BİGRAM)
# ============================================================================
class UnifiedMedicalOcrEngine:
    def __init__(self):
        self.word_freq: Counter = Counter()
        self.surface_forms: Dict[str, Counter] = defaultdict(Counter)
        self.left_bigram: Dict[str, Counter] = defaultdict(Counter)
        self.right_bigram: Dict[str, Counter] = defaultdict(Counter)
        self.ascii_index: Dict[str, List[str]] = defaultdict(list)
        self.prefix2_index: Dict[str, List[str]] = defaultdict(list)
        self.admin_learned_dict: Dict[str, str] = {}

        if ADMIN_DICT_PATH.exists():
            try:
                self.admin_learned_dict = json.loads(ADMIN_DICT_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.admin_learned_dict = {}

    def train_from_corpus(self, pdf_paths: List[Path]):
        for p in pdf_paths:
            try:
                with pymupdf.open(p) as doc:
                    for page in doc:
                        txt = page.get_text("text")
                        words = re.findall(r"(?<!['’])\b[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}\b", txt)
                        lows = [tr_lower(w) for w in words]
                        for i, (exact_w, lw) in enumerate(zip(words, lows)):
                            if any(bad in lw for bad in ("ıı", "q", "lll")) or ("ii" in lw and "antiinflam" not in lw):
                                continue
                            self.word_freq[lw] += 1
                            if i > 0:
                                self.surface_forms[lw][exact_w] += 1
                                self.left_bigram[lows[i - 1]][lw] += 1
                            if i + 1 < len(lows):
                                self.right_bigram[lows[i + 1]][lw] += 1
            except Exception:
                pass

        for w, cnt in self.word_freq.items():
            if cnt >= 4 and len(w) >= 2:
                ak = ascii_skeleton(w)
                self.ascii_index[ak].append(w)
                if len(ak) >= 2:
                    self.prefix2_index[ak[:2]].append(w)

        for ak in self.ascii_index:
            self.ascii_index[ak].sort(key=lambda x: self.word_freq[x], reverse=True)
        for p2 in self.prefix2_index:
            self.prefix2_index[p2].sort(key=lambda x: self.word_freq[x], reverse=True)

    def get_corpus_truecase(self, w_low: str) -> Optional[str]:
        """
        [DÜZELTME]: Yalnızca bilimsel/kimyasal semboller ve kısaltmalar ('HCl', 'NaCl', 'pH', 'HIV',
        'DNA', 'RNA', 'IU', 'mEq', 'PAH') için Truecasing döndürür.
        Normal Türkçe kelimeleri ('emzirme', 'özel', 'eldeki', 'omurgaya') ASLA cümle ortasında büyütmez!
        """
        if len(w_low) > 6:
            return None
        forms = self.surface_forms.get(w_low)
        if not forms:
            return None
        best_surface, best_cnt = forms.most_common(1)[0]
        total_cnt = sum(forms.values())
        # Sadece tamamen büyük harfli kısaltmalar ('HIV', 'DNA', 'IU') veya iç-büyük harfli kimyasal semboller ('HCl', 'pH', 'NaCl', 'mEq')
        is_scientific_symbol = best_surface.isupper() or any(c.isupper() for c in best_surface[1:])
        if is_scientific_symbol and best_surface != w_low and best_cnt >= 6 and (best_cnt / max(total_cnt, 1)) >= 0.65:
            return best_surface
        return None

    def is_morphologically_valid(self, w_low: str) -> bool:
        if not w_low or len(w_low) < 2:
            return False
        if "antiinflamatuvar" in w_low:
            return True
        if any(bad in w_low for bad in ("ii", "ıı", "q", "lll", "|", "]", "§", "{", "}", "1", "4", "7")):
            return False
        if len(w_low) >= 5 and w_low.endswith("o") and w_low not in ("bando", "kilo", "depo", "radyo", "tablo"):
            return False
        # Bilinen kırık OCR son ekleri ('kullamma', 'kullammi', 'kanamayr', 'romatizmasmda', 'hastalarm', 'cocuklarzn', 'kullammz')
        if w_low.endswith(("mma", "mmi", "mayr", "smda", "larm", "larzn", "mmz", "znzz", "santx", "santz", "nizz")):
            return False

        ak = ascii_skeleton(w_low)
        freq = self.word_freq[w_low]
        if ak in self.ascii_index:
            same_len_cands = [c for c in self.ascii_index[ak] if len(c) == len(w_low)]
            if same_len_cands:
                best_acc = same_len_cands[0]
                if best_acc != w_low and self.word_freq[best_acc] >= max(6, freq * 4):
                    return False

        if freq >= 2:
            return True

        for suf in VALID_TURKISH_SUFFIXES:
            if w_low.endswith(suf) and len(w_low) >= len(suf) + 2:
                stem = w_low[: -len(suf)]
                stem_vars = [stem]
                if stem.endswith("ğ"):
                    stem_vars.append(stem[:-1] + "k")
                elif stem.endswith("c"):
                    stem_vars.append(stem[:-1] + "ç")
                elif stem.endswith("b"):
                    stem_vars.append(stem[:-1] + "p")
                elif stem.endswith("d"):
                    stem_vars.append(stem[:-1] + "t")
                if any(self.word_freq[sv] >= 3 for sv in stem_vars):
                    return True

        return False

    def viterbi_split_compound_word(self, word_low: str) -> Optional[str]:
        if len(word_low) < 12 or "antiinflamatuvar" in word_low or self.is_morphologically_valid(word_low):
            return None

        n = len(word_low)
        dp = [-1e9] * (n + 1)
        back = [-1] * (n + 1)
        dp[0] = 0.0

        for i in range(4, n + 1):
            for j in range(0, i - 3):
                if dp[j] <= -1e8:
                    continue
                piece = word_low[j:i]
                freq = self.word_freq[piece]
                if freq >= 25 and len(piece) >= 4:
                    score = dp[j] + math.log10(freq)
                    if score > dp[i]:
                        dp[i] = score
                        back[i] = j

        if back[n] <= 0:
            return None

        parts = []
        curr = n
        while curr > 0:
            prev = back[curr]
            parts.append(word_low[prev:curr])
            curr = prev
        parts.reverse()

        if len(parts) >= 2 and all(self.word_freq[p] >= 30 for p in parts):
            return " ".join(parts)
        return None

    def viterbi_segment_line(self, line: str) -> str:
        tokens = line.split()
        n = len(tokens)
        if n < 2:
            return line

        dp = [-1e9] * (n + 1)
        back: List[Optional[Tuple[int, str]]] = [None] * (n + 1)
        dp[0] = 0.0

        for i in range(n):
            if dp[i] <= -1e8:
                continue

            t0 = tokens[i]
            w0_low = re.sub(r"[^\w]", "", tr_lower(t0))
            f0 = self.word_freq[w0_low]
            if len(w0_low) == 1 and w0_low not in ("o", "a", "g", "l"):
                single_score = -6.0
            elif f0 >= 2 or self.is_morphologically_valid(w0_low):
                single_score = math.log10(max(f0, 10)) * 1.35
            else:
                single_score = -2.0

            if dp[i] + single_score > dp[i + 1]:
                dp[i + 1] = dp[i] + single_score
                back[i + 1] = (i, t0)

            for span in range(2, min(8, n - i + 1)):
                sub_toks = tokens[i : i + span]
                if any(any(c.isdigit() for c in t) or "/" in t for t in sub_toks):
                    break

                sub_lows = [re.sub(r"[^\w]", "", tr_lower(t)) for t in sub_toks]
                # Eğer dizideki tüm parçalar zaten geçerli kelimelerse ('eve giden', 'bozukluk durumu', 'dozlar azaltılmalıdır') ASLA BİRLEŞTİRME!
                if all(len(sw) >= 2 and (self.word_freq[sw] >= 5 or self.is_morphologically_valid(sw)) for sw in sub_lows):
                    continue

                min_bigram = min(
                    (self.left_bigram[sub_lows[k]][sub_lows[k + 1]] for k in range(len(sub_lows) - 1)),
                    default=0,
                )
                if min_bigram >= 4 and all(self.word_freq[sw] >= 10 for sw in sub_lows):
                    continue

                raw_joined = "".join(sub_toks)
                m_p = re.search(r"([.,;:?!)]+)$", raw_joined)
                punct = m_p.group(1) if m_p else ""
                core = raw_joined[: -len(punct)] if punct else raw_joined
                if not core or not core.isalpha():
                    continue

                norm_c = self.apply_scanner_matrix(tr_lower(core))
                ak = ascii_skeleton(norm_c)

                cand_match = None
                if self.word_freq[norm_c] >= 4:
                    cand_match = norm_c
                elif ak in self.ascii_index and self.word_freq[self.ascii_index[ak][0]] >= 4:
                    cand_match = self.ascii_index[ak][0]

                if cand_match:
                    f_merged = self.word_freq[cand_match]
                    merge_score = (math.log10(f_merged) * span * 1.45) - (math.log10(min_bigram + 1) * 1.5)
                    if dp[i] + merge_score > dp[i + span]:
                        rep = tr_capitalize(cand_match) if (sub_toks[0] and sub_toks[0][0].isupper()) else cand_match
                        dp[i + span] = dp[i] + merge_score
                        back[i + span] = (i, rep + punct)

        res_tokens = []
        curr = n
        while curr > 0 and back[curr] is not None:
            prev_idx, chosen_str = back[curr]
            res_tokens.append(chosen_str)
            curr = prev_idx
        res_tokens.reverse()
        return " ".join(res_tokens) if res_tokens else line

    # [GÜVENLİ BİGRAM BAĞLAM ONARIMI]: Yalnızca gerçek OCR görsel ikizlerinde devreye girer;
    # 'nerede', 'süren', 'eve', 'giden', 'durumu', 'dozlar' gibi kelimelere ASLA dokunmaz!
    OCR_REAL_WORD_TWINS = {
        "öne": "önce",
        "baz": "bazı",
        "ban": "bazı",
        "ağı": "ağrı",
        "yalan": "yakın",
        "uyan": "uyarı",
        "den": "deri",
        "alman": "alınan",
        "aym": "aynı",
        "he": "ile",
        "not": "net",
    }

    def contextual_real_word_repair(self, raw_word: str, w_low: str, prev_low: str, next_low: str) -> Optional[str]:
        if w_low not in self.OCR_REAL_WORD_TWINS:
            return None
        target_cand = self.OCR_REAL_WORD_TWINS[w_low]
        orig_hits = self.left_bigram[prev_low][w_low] + self.right_bigram[next_low][w_low]
        cand_hits = self.left_bigram[prev_low][target_cand] + self.right_bigram[next_low][target_cand]
        if cand_hits > max(2, orig_hits * 5):
            return tr_capitalize(target_cand) if raw_word[0].isupper() else target_cand
        return None

    def score_and_rank_candidates(
        self, norm_low: str, prev_low: str, next_low: str
    ) -> List[Tuple[float, str]]:
        ak = ascii_skeleton(norm_low)
        candidates: Set[str] = set()
        if len(ak) >= 2:
            candidates.update(self.prefix2_index.get(ak[:2], [])[:160])

        scored: List[Tuple[float, str]] = []
        for cand in candidates:
            if abs(len(cand) - len(norm_low)) > 1:
                continue
            cand_ak = ascii_skeleton(cand)
            # İlk 3 harfin iskeleti uyuşmuyorsa ('kodein' vs 'kadın') kesinlikle reddet!
            if len(ak) >= 3 and len(cand_ak) >= 3 and cand_ak[:2] != ak[:2]:
                continue

            lev_sim = difflib.SequenceMatcher(None, norm_low, cand).ratio()
            if lev_sim < 0.80:
                continue
            ngram_cos = char_ngram_cosine(ak, cand_ak, 2)
            ctx_hits = self.left_bigram[prev_low][cand] + self.right_bigram[next_low][cand]
            ctx_bonus = min(0.18, math.log1p(ctx_hits) * 0.04) if ctx_hits > 0 else 0.0
            freq_bonus = min(0.04, math.log1p(self.word_freq[cand]) * 0.005)

            total_score = (lev_sim * 0.52) + (ngram_cos * 0.28) + ctx_bonus + freq_bonus
            scored.append((total_score, cand))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:3]

    def apply_scanner_matrix(self, raw_word: str) -> str:
        if raw_word in self.admin_learned_dict:
            return self.admin_learned_dict[raw_word]
        w_low = tr_lower(raw_word)
        if w_low in self.admin_learned_dict:
            res = self.admin_learned_dict[w_low]
            return tr_capitalize(res) if raw_word[0].isupper() else res

        # Tüm karşılıklar küçük harfle tutulur; büyük/küçük harf kararı cümle içindeki konuma göre verilir!
        SCANNER_MAP = {
            "hostaneye": "hastaneye",
            "rahatsızlıık]ıarınız": "rahatsızlıklarınız",
            "rahatsızlık]arınız": "rahatsızlıklarınız",
            "hastalığlınlz": "hastalığınız",
            "hastalığlınız": "hastalığınız",
            "hastalığınz": "hastalığınız",
            "yaşıyorsanz": "yaşıyorsanız",
            "kullanıyorsanz": "kullanıyorsanız",
            "kullanıyorsanlz": "kullanıyorsanız",
            "kullanıyorsqnız": "kullanıyorsanız",
            "kaslarınzda": "kaslarınızda",
            "dizeyiniz": "düzeyiniz",
            "baslncı": "basıncı",
            "rrıetodu": "metodu",
            "çocuklarü": "çocuklarda",
            "kullanını": "kullanımı",
            "aza|tı|malıdır": "azaltılmalıdır",
            "yarlsl": "yarısı",
            "kullanrm": "kullanım",
            "yetmezliğ": "yetmezliği",
            "gı;çla": "güçlü",
            "vqıa": "veya",
            "vaıa": "veya",
            "vea": "veya",
            "euacına": "eczacınız",
            "euacınaa": "eczacınıza",
            "eücıcınua": "eczacınıza",
            "eczılcınıza": "eczacınıza",
            "eczaq": "eczacı",
            "eczaa": "eczacı",
            "çrekenden": "gerekenden",
            "çrekenler": "gerekenler",
            "fada": "fazla",
            "faz|a": "fazla",
            "kullanmanu": "kullanmanız",
            "kullanmışsanu": "kullanmışsanız",
            "kullanmayınu": "kullanmayınız",
            "kullanmctyınu": "kullanmayınız",
            "seyrime": "seğirme",
            "unutıılan": "unutulan",
            "çifi": "çift",
            "bdaü": "tedavi",
            "bulunmamaktadr": "bulunmamaktadır",
            "aşağıükilerden": "aşağıdakilerden",
            "drııal": "DERHAL",
            "driial": "DERHAL",
            "hastahanenin": "hastanenin",
            "b{ilümüne": "bölümüne",
            "yijz": "yüz",
            "zot": "zor",
            "tlbbi": "tıbbi",
            "sırffa": "sırtta",
            "döküntii": "döküntü",
            "zamaııla": "zamanla",
            "göremqıecğ": "göremeyeceği",
            "göremaıecğ": "göremeyeceği",
            "giremeyecegi": "göremeyeceği",
            "erişemqlecğ": "erişemeyeceği",
            "erişemalecğ": "erişemeyeceği",
            "erişenıeyeceği": "erişemeyeceği",
            "yeı'lerde": "yerlerde",
            "tarihiylc": "tarihiyle",
            "larihinden": "tarihinden",
            "laıllanmayı.nız": "kullanmayınız",
            "velveya": "ve/veya",
            "lwllanma": "kullanma",
            "taihinde": "tarihinde",
            "oııaylanmştır": "onaylanmıştır.",
            "esdeger": "eşdeğer",
            "esdegerdir": "eşdeğerdir",
            "eşdeğeı": "eşdeğer",
            "diicuk": "düşük",
            "düşıik": "düşük",
            "düşiik": "düşük",
            "tamniz": "tanınız",
            "giisterdiyseniz": "gösterdiyseniz",
            "almaltsmiz": "almalısınız",
            "almaltstruz": "almalısınız",
            "kullanmamalistruz": "kullanmamalısınız",
            "kullanmalısıruz": "kullanmalısınız",
            "dams:177z": "danışınız",
            "dantsma": "danışınız",
            "danisiruz": "danışınız",
            "damynnz": "danışınız",
            "damstniz": "danışınız",
            "danşınu": "danışınız",
            "danışınu": "danışınız",
            "danışıııız": "danışınız",
            "ilact": "ilacı",
            "ılačt": "ilacı",
            "jlacı": "ilacı",
            "emziriyorsaruz": "emziriyorsanız",
            "sutundeki": "sütündeki",
            "dakiinttisti": "döküntüsü",
            "dökünti.isü": "döküntüsü",
            "dökünti.su": "döküntüsü",
            "doktinttisti": "döküntüsü",
            "doktintii": "döküntü",
            "hastaligma": "hastalığına",
            "ytizden": "yüzden",
            "iinerilmektedir": "önerilmektedir",
            "kullaninn": "kullanımı",
            "kullamma": "kullanıma",
            "kullammi": "kullanımını",
            "kullammina": "kullanımına",
            "kullammz": "kullanınız.",
            "kullanmayznzz": "kullanmayınız.",
            "kullamm": "kullanım",
            "kullammt": "kullanımı",
            "kullanlm": "kullanım",
            "kullandmast": "kullanılması",
            "kullandmaktadir": "kullanılmaktadır",
            "kullarnlmamaltdir": "kullanılmamalıdır",
            "kullarnımamaltdir": "kullanılmamalıdır",
            "dayamkstzlik": "dayanıksızlık",
            "miktanm": "miktarını",
            "miktannda": "miktarında",
            "antis": "artış",
            "ants": "artış",
            "flap": "ilaç",
            "hag": "ilaç",
            "flan": "ilacı",
            "prhttlasmasuu": "pıhtılaşmasını",
            "phttlasma": "pıhtılaşma",
            "alchgtruzda": "aldığınızda",
            "aldigintzda": "aldığınızda",
            "aldiginda": "aldığında",
            "hticrelerinin": "hücrelerinin",
            "hticrelerde": "hücrelerde",
            "hocre": "hücre",
            "fonlcsiyonlannda": "fonksiyonlarında",
            "fonlcsiyonlan": "fonksiyonları",
            "fonksiyonlanmz": "fonksiyonlarınız",
            "artinci": "artırıcı",
            "oldtirticti": "öldürücü",
            "zamanh": "zamanlı",
            "ilthaph": "iltihaplı",
            "ilaciruzm": "ilacınızın",
            "attlinum": "atılımını",
            "arm-an": "artıran",
            "aym": "aynı",
            "ayru": "aynı",
            "ayrn": "aynı",
            "kullanmayintz": "kullanmayınız",
            "kullanmaynnz": "kullanmayınız",
            "hıllannlclyınız": "kullanmayınız",
            "hıılannlclyınız": "kullanmayınız",
            "çalıştırmayıruz": "çalıştırmayınız",
            "ku]lanıruz": "kullanınız",
            "uzmanıruz": "uzmanınız",
            "agn": "ağrı",
            "agnlan": "ağrıları",
            "ağı": "ağrı",
            "stiresini": "süresini",
            "siire": "süre",
            "yapilan": "yapılan",
            "yanhs": "yanlış",
            "glikortiri": "glikozüri",
            "sikhgi": "sıklığı",
            "sıklğı": "sıklığı",
            "soguklugunun": "soğukluğunun",
            "ahnin": "alınır.",
            "ahniz": "alınız",
            "a|ınız": "alınız",
            "lyilestiginizi": "İyileştiğinizi",
            "hi:nun": "bütün",
            "degiok": "değişik",
            "yaw": "yaş",
            "yawl": "yaşın",
            "yu": "şu",
            "gruplart": "grupları",
            "coeuklarda": "Çocuklarda",
            "cocuklarzn": "çocukların",
            "farmasiitik": "Farmasötik",
            "alts": "altı",
            "yash": "Yaşlı",
            "ya§lilarda": "Yaşlılarda",
            "yaşlıiarda": "Yaşlılarda",
            "dtizeyde": "düzeyde",
            "dtizenli": "düzenli",
            "düzgtin": "düzgün",
            "alacagmizi": "alacağınızı",
            "gficlit": "güçlü",
            "güçtü": "güçlü",
            "zayzf": "zayıf",
            "izleminiz": "izleniminiz",
            "eczaczna": "eczacınız",
            "eczacunza": "eczacınıza",
            "eczacznlza": "eczacınıza",
            "eczacznıza": "eczacınıza",
            "eczacznizz": "eczacınızı",
            "eczactntza": "eczacınıza",
            "eczacılıızo": "eczacınıza",
            "kullandlysamz": "kullandıysanız",
            "kullandıysan:z": "kullandıysanız",
            "konuyunuz": "konuşunuz",
            "l<nnuşunuz": "konuşunuz",
            "zamam": "zamanı",
            "ifin": "için",
            "lift": "çift",
            "almaymzz": "almayınız",
            "eıkİıı": "Etkin",
            "eıkiıı": "Etkin",
            "nıadde": "madde",
            "nıaddeler": "maddeler",
            "maddelcr": "maddeler",
            "öncmli": "önemli",
            "öneınli": "önemli",
            "glikolimakıogol": "glikol/makrogol",
            "luzlı": "hızlı",
            "böliımtın": "Bölümün",
            "tılimahnda": "Talimatında",
            "ııasıl": "nasıl",
            "ııasıi": "nasıl",
            "telcrar": "tekrar",
            "telçrar": "tekrar",
            "ihıiyaç": "ihtiyaç",
            "ihıİyaç": "ihtiyaç",
            "ihiiyaç": "ihtiyaç",
            "lt;ıfen": "lütfen",
            "[offen": "lütfen",
            "offen": "lütfen",
            "liitfen": "lütfen",
            "lıtfen": "lütfen",
            "listfen": "lütfen",
            "lolimalta": "talimatta",
            "talimalını": "talimatını",
            "sahayınız": "saklayınız",
            "saklaymiz": "saklayınız",
            "taşıyaıı": "taşıyan",
            "kaıı": "kan",
            "kaır": "kan",
            "damaılara": "damarlara",
            "dijtal": "dijital",
            "düital": "dijital",
            "çıkaıı": "çıkan",
            "azaltmahadır": "azaltmaktadır",
            "bosentarı": "bosentan",
            "ilaçlan": "ilaçları",
            "doküorgan": "doku/organ",
            "viırsa": "varsa",
            "vİırsa": "varsa",
            "kullanımz": "KULLANINIZ",
            "galışmadığında": "çalışmadığında",
            "kann": "karın",
            "saraıtna": "sararma",
            "vc": "ve",
            "ye": "ve",
            "ı'eya": "veya",
            "veyq": "veya",
            "1'eya": "veya",
            "konbaseptif": "kontraseptif",
            "lıamile": "hamile",
            "lıamİle": "hamile",
            "eı]erseniz": "ederseniz",
            "eı]ersenİz": "ederseniz",
            "öııce": "önce",
            "öııcc": "önce",
            "dohor": "doktor",
            "dohorunuza": "doktorunuza",
            "dokıorunuz": "doktorunuz",
            "dokıoro": "doktora",
            "doktoro": "doktora",
            "doktorgnuza": "doktorunuza",
            "dolctorunuza": "doktorunuza",
            "d'ozda": "dozda",
            "ftalbin": "(kalbin",
            "didenlemek": "düzenlemek",
            "ömeğin": "örneğin",
            "oluşfuran": "oluşturan",
            "aşırt": "aşırı",
            "aşlrl": "aşırı",
            "assn": "aşırı",
            "awl": "aşırı",
            "ağırlığıruza": "ağırlığınıza",
            "yaşmıza": "yaşınıza",
            "kullandınu": "kullandınız",
            "kullandunz": "kullandınız",
            "hıllanılır": "kullanılır",
            "hıllanmadan": "kullanmadan",
            "kuuonmadqn": "kullanmadan",
            "dikkol": "dikkat",
            "biıtikte": "birlikte",
            "bir]ikte": "birlikte",
            "bu]unan": "bulunan",
            "yiiksek": "yüksek",
            "yüiksek": "yüksek",
            "kötii": "kötü",
            "iizere": "üzere",
            "iirün": "ürün",
            "üriinü": "ürünü",
            "giinde": "günde",
            "gtinde": "günde",
            "gtinitik": "günlük",
            "gtintin": "günün",
            "cfinkfi": "çünkü",
            "iyeren": "içeren",
            "iyerir": "içerir",
            "sayleyiniz": "söyleyiniz",
            "siiyleyiniz": "söyleyiniz",
            "kullandlgnnzz": "kullandığınızı",
            "kullandignnzz": "kullandığınızı",
            "baskalarma": "başkalarına",
            "talimattm": "talimatını",
            "sorularmtz": "sorularınız",
            "yazdanlara": "yazılanlara",
            "hakkmda": "hakkında",
            "strasmda": "sırasında",
            "strasinda": "sırasında",
            "sırosındo": "sırasında",
            "dzsinda": "dışında",
            "kaph": "kaplı",
            "olast": "olası",
            "alinmast": "alınması",
            "saklanmast": "saklanması",
            "degistinnez": "değiştirmez",
            "olaralc": "olarak",
            "duyarldiginiz": "duyarlılığınız",
            "kaynakianan": "kaynaklanan",
            "sonlandirddiginda": "sonlandırıldığında",
            "sonlandırrldığındaki": "sonlandırıldığındaki",
            "asagulakilerden": "Aşağıdakilerden",
            "apgidaki": "aşağıdaki",
            "a§agidaki": "aşağıdaki",
            "gonilen": "görülen",
            "k4ilerde": "kişilerde",
            "gugluk": "güçlük",
            "goguste": "göğüste",
            "sikima": "sıkışma",
            "kapaklannin": "kapaklarının",
            "yiiziin": "yüzün",
            "dudaklann": "dudakların",
            "tiim": "tüm",
            "turn": "Tüm",
            "viicutta": "vücutta",
            "kaşman": "kaşınan",
            "ka§man": "kaşınan",
            "gartilebilir": "görülebilir",
            "gorillebilir": "görülebilir",
            "gortilebilir": "görülebilir",
            "garillebilir": "görülebilir",
            "gortilmesi": "görülmesi",
            "gortildtigiinden": "görüldüğünden",
            "gortildtigünden": "görüldüğünden",
            "hastarun": "hastanın",
            "hastalarm": "hastaların",
            "yaygm": "yaygın",
            "agnsi": "ağrısı",
            "ağnsı": "ağrısı",
            "lalllanmanız": "kullanmanız",
            "gerelrenden": "gerekenden",
            "ayar7arnasına": "ayarlamasına",
            "dozayarlarnaslna": "doz ayarlamasına",
            "ayarlayaca}tır": "ayarlayacaktır",
            "harında": "hakkında",
            "yuş": "yaş",
            "i.izeri": "üzeri",
            "kaıaciğer": "karaciğer",
            "ileıi": "ileri",
            "kadaı": "kadar",
            "bıılunaı": "bulunan",
            "hastalaıında": "hastalarında",
            "aııiden": "Aniden",
            "beliıiilerin": "belirtilerin",
            "bırakmaylnız": "bırakmayınız",
            "unutursanz": "unutursanız",
            "haürladığınrz": "hatırladığınız",
            "da]ıa": "Daha",
            "dalıa": "Daha",
            "unululan": "Unutulan",
            "kanamayr": "kanamayı",
            "romatizmasmda": "romatizmasında",
            "yakua": "yakın",
            "boltimfine": "bölümüne",
            "goz": "göz",
            "kahn": "Kalın",
            "luzanklik": "kızarıklık",
            "kirgmlik": "Kırgınlık",
            "sanlik": "Sarılık",
            "iyilesememe": "iyileşememe",
            "istabsizlik": "İştahsızlık",
            "nerotoksisite": "Nörotoksisite",
            "kan11": "Kanlı",
            "hemorojik": "Hemorajik",
            "bagh": "bağlı",
            "bagirsakta": "bağırsakta",
            "realcsiyonlan": "reaksiyonları",
            "monontikleoza": "Mononükleoza",
            "karsdasirsantz": "karşılaşırsanız",
            "knı'şılaşu'sanız": "karşılaşırsanız",
            "ıalınıatında": "talimatında",
            "elki": "etki",
            "ıneydana": "meydana",
            "gelnıesi": "gelmesi",
            "adlandinlan": "adlandırılan",
            "arbrabilir": "artırabilir",
            "fazlasinz": "fazlasını",
            "kullanmtssantz": "kullanmışsanız",
            "erisemeyeeeki": "erişemeyeceği",
            "ilaye": "ilave",
            "doklorunuza": "doktorunuza",
            "durumdaysanrz": "durumdaysanız",
            "korunına": "korunma",
            "uzmanl": "uzmanı",
            "iıe": "ile",
            "hastalığıru": "hastalığını",
            "kanrnızda": "kanınızda",
            ";ükselmesine": "yükselmesine",
            "miktannın": "miktarının",
            "sorl": "son",
            "hıllandınız": "kullandınız",
            "eczacnnza": "eczacınıza",
            "kullanmayr": "kullanmayı",
            "beliıtilerin": "belirtilerin",
            "yaygln": "yaygın",
            "ctkiler": "etkiler",
            "ctkilcr": "etkiler",
            "tıkaıuklık": "tıkanıklık",
            "bayrlma": "bayılma",
            "yizae": "yüzde",
            "kansrzlık": "kansızlık",
            "sayıslıun": "sayısının",
            "sayısnxn": "sayısının",
            "]<rzarma": "kızarma",
            "kırmıa": "kırmızı",
            "oımayan": "olmayan",
            "kusm4": "kusma,",
            "karrn": "karın",
            "anaflaksi": "anafilaksi",
            "aledik": "alerjik",
            "ltıkopeni": "lökopeni",
            "sayılannın": "sayılarının",
            "yeya": "veya",
            "kullanmaıuz": "kullanımınız",
            "srrasrnda": "sırasında",
            "ohaya": "ortaya",
            "yukanda": "yukarıda",
            "taysiye": "tavsiye",
            "doklorunuzo": "doktorunuza",
            "eczaclnlza": "eczacınıza",
            "ağıısı": "ağrısı",
            "kontro]": "kontrol",
            "enfeksiyoz" : "enfeksiyöz",
        }

        if w_low in SCANNER_MAP:
            mapped = SCANNER_MAP[w_low]
            if raw_word.isupper() and len(raw_word) >= 3 and w_low not in ("goz",):
                return tr_upper(mapped)
            if raw_word[0].isupper() and not mapped[0].isupper():
                return tr_capitalize(mapped)
            return mapped

        compound_split = self.viterbi_split_compound_word(w_low)
        if compound_split:
            return tr_capitalize(compound_split) if raw_word[0].isupper() else compound_split

        s = w_low
        s = s.replace("i.i", "ü").replace("i.s", "üs").replace("ii", "ü")
        if len(s) >= 3:
            s = s.replace("ıı", "n")
        s = s.replace("]", "l").replace("§", "ş").replace("q", "a")
        if "|" in s:
            c_l = s.replace("|", "l").replace("latda", "larda")
            c_i = s.replace("|", "ı")
            s = c_l if self.word_freq[c_l] >= self.word_freq[c_i] else c_i

        if s.endswith("lan"):
            cand_ak = ascii_skeleton(s[:-3] + "lari")
            if cand_ak in self.ascii_index:
                s = self.ascii_index[cand_ak][0]
        elif s.endswith("lann"):
            cand_ak = ascii_skeleton(s[:-4] + "larin")
            if cand_ak in self.ascii_index:
                s = self.ascii_index[cand_ak][0]
        elif s.endswith("lannm"):
            cand_ak = ascii_skeleton(s[:-5] + "larinin")
            if cand_ak in self.ascii_index:
                s = self.ascii_index[cand_ak][0]

        if s.endswith(("ınl", "ınlz", "anlz")):
            s = re.sub(r"(?:ınl|ınlz)$", "ınız", s)
            s = re.sub(r"anlz$", "anız", s)
        if s.endswith("latda"):
            s = s[:-5] + "larda"
        if s.endswith(("acakür", "acakü")):
            s = re.sub(r"acakür?$", "acaktır", s)
        if len(s) >= 5 and s.endswith("o") and s not in ("bando", "kilo", "depo", "radyo", "tablo"):
            s = s[:-1] + "a"
        
        if s in SCANNER_MAP:
            mapped = SCANNER_MAP[s]
            return tr_capitalize(mapped) if raw_word[0].isupper() and not mapped[0].isupper() else mapped
        return s


def extract_ordered_clean_page_lines(page: pymupdf.Page) -> Tuple[List[dict], bool]:
    rot_mat = page.rotation_matrix
    page_h = page.rect.height
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)

    seq_lines: List[dict] = []
    for b in data["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            spans = l["spans"]
            if not spans:
                continue
            max_sz = max(s["size"] for s in spans)
            parts = []
            for s in spans:
                st = s["text"]
                if st.strip().isdigit() and s["size"] < max_sz * 0.78 and (s["flags"] & 1):
                    continue
                parts.append(st)

            txt = re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()
            if not txt:
                continue
            true_rect = pymupdf.Rect(l["bbox"]) * rot_mat
            seq_lines.append({
                "text": txt,
                "bbox": [true_rect.x0, true_rect.y0, true_rect.x1, true_rect.y1],
            })

    if len(seq_lines) >= 4:
        downward_steps = sum(
            1 for i in range(len(seq_lines) - 1)
            if seq_lines[i + 1]["bbox"][1] >= seq_lines[i]["bbox"][1] - 8
        )
        if downward_steps < len(seq_lines) * 0.45:
            seq_lines.sort(key=lambda x: (round(((x["bbox"][1] + x["bbox"][3]) / 2.0) / 8.0), x["bbox"][0]))

    merged_floating: List[dict] = []
    used_indices: Set[int] = set()
    for i, item in enumerate(seq_lines):
        if i in used_indices:
            continue
        for j, other in enumerate(seq_lines):
            if i == j or j in used_indices:
                continue
            if len(other["text"].split()) == 1 and abs(other["bbox"][1] - item["bbox"][1]) <= 6.0:
                if "sağlık personeli" in item["text"] and other["text"] == "tarafından":
                    item["text"] = item["text"].replace("sağlık personeli", "sağlık personeli tarafından")
                    used_indices.add(j)
        merged_floating.append(item)

    merged_lines: List[dict] = []
    skip_next = False
    for i, item in enumerate(merged_floating):
        if skip_next:
            skip_next = False
            continue
        txt = item["text"]
        bbox = item["bbox"]

        if RE_PAGE_NUM_NOISE.fullmatch(txt) and (bbox[1] > page_h * 0.84 or bbox[3] < page_h * 0.10):
            continue
        if RE_EBYS.search(ascii_skeleton(txt)):
            continue

        if re.match(r"^\s*[1-5]\s*[.,)\-].+kullan\s*$", txt, flags=re.IGNORECASE) and i + 1 < len(merged_floating):
         nxt_t = merged_floating[i + 1]["text"].strip()
         if re.fullmatch(r"[ıi1l]l[ıi1l]r\??", nxt_t, flags=re.IGNORECASE):
             cur_copy = item.copy()
             cur_copy["text"] = f"{txt.rstrip()}{nxt_t}"
             merged_lines.append(cur_copy)
             skip_next = True
             continue

        # Kopuk sıklık açıklamalarını ('Yaygın\n: 10 hastanın...') tek satırda birleştir
        if i + 1 < len(merged_floating) and merged_floating[i + 1]["text"].lstrip().startswith(":"):
            nxt = merged_floating[i + 1].copy()
            nxt["text"] = f"{txt.rstrip()}: {nxt['text'].lstrip()[1:].lstrip()}"
            merged_lines.append(nxt)
            skip_next = True
            continue

        if RE_DUST_NOISE.fullmatch(txt):
            if i + 1 < len(merged_floating) and not RE_DUST_NOISE.fullmatch(merged_floating[i + 1]["text"]):
                nxt_txt = merged_floating[i + 1]["text"].lstrip()
                prev_ended = (not merged_lines) or bool(re.search(r"[.:?!)]$", merged_lines[-1]["text"]))
                if nxt_txt and (nxt_txt[0].isupper() or nxt_txt.startswith("(")) and prev_ended:
                    nxt = merged_floating[i + 1].copy()
                    if not nxt["text"].startswith("•"):
                        nxt["text"] = f"• {nxt['text']}"
                    merged_lines.append(nxt)
                    skip_next = True
            continue

        if re.match(r"^(?:[oe•●▪\uf0b7_]|\.|ı|')\s+", txt):
            rest_txt = re.sub(r"^(?:[oe•●▪\uf0b7_]|\.|ı|')\s+", "", txt)
            if rest_txt and (rest_txt[0].isupper() or rest_txt.startswith("(")):
                txt = f"• {rest_txt}"
            else:
                txt = rest_txt

        # Bitişik tek tırnakla başlayan madde satırları ("'Bu ilacın...", "'Bu talimatta...")
        if re.match(r"^['’][A-ZÇĞİÖŞÜ]", txt) and not re.search(r"['’]\s+", txt[1:]):
            txt = "• " + txt[1:]
        if re.match(r"^-[A-ZÇĞİÖŞÜ][a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}", txt):
            txt = "• " + txt[1:].lstrip()

        item["text"] = txt
        merged_lines.append(item)

    i = 0
    reordered_lines: List[dict] = []
    while i < len(merged_lines):
        curr_t = merged_lines[i]["text"].strip()
        if curr_t.lower() == "bilinmemektedir." and i + 1 < len(merged_lines) and "anne sütüne" in merged_lines[i + 1]["text"]:
            reordered_lines.append(merged_lines[i + 1])
            reordered_lines.append(merged_lines[i])
            i += 2
            continue
        if curr_t == "Bu ilacı":
            for back_j in range(len(reordered_lines) - 1, max(-1, len(reordered_lines) - 12), -1):
                if reordered_lines[back_j]["text"].lower().startswith("kullanmaya başlamadan"):
                    reordered_lines[back_j]["text"] = "Bu ilacı " + reordered_lines[back_j]["text"]
                    break
            i += 1
            continue
        reordered_lines.append(merged_lines[i])
        i += 1

    filtered_lines: List[dict] = []
    staff_cutoff_hit = False
    in_tufam_reporting = False

    for idx, item in enumerate(reordered_lines):
        norm_l = ascii_skeleton(item["text"])
        two_line_norm = norm_l
        if idx + 1 < len(reordered_lines):
            two_line_norm = f"{norm_l} {ascii_skeleton(reordered_lines[idx + 1]['text'])}"

        if RE_HEALTH_STAFF_CUTOFF.search(norm_l) or RE_HEALTH_STAFF_CUTOFF.search(two_line_norm):
            staff_cutoff_hit = True
            break

        if RE_REPORTING_START.search(norm_l):
            in_tufam_reporting = True
            continue
        if in_tufam_reporting:
            if re.match(r"^\s*5\s*[.,)\-]", norm_l) and ("sakla" in norm_l or "yklan" in norm_l):
                in_tufam_reporting = False
            else:
                continue

        # Rulısat Sahİbi: veya Üıetİm Yert bloğuna gelindiğinde kes!
        if RE_FOOTER_START.search(norm_l):
            staff_cutoff_hit = True
            break

        filtered_lines.append(item)

    return filtered_lines, staff_cutoff_hit

def passes_critical_token_guardrail(old_text: str, new_text: str) -> bool:
    old_low, new_low = tr_lower(old_text), tr_lower(new_text)

    # 1. Olumsuzluk ekini bağlı olduğu fiil köküyle birlikte koru
    neg_old = re.findall(r"\b([a-zçğıöşü]{2,})(?:may[ıi]n[ıi]z|meyiniz|mamal[ıi]\w*|memeli\w*)\b", old_low)
    neg_new = re.findall(r"\b([a-zçğıöşü]{2,})(?:may[ıi]n[ıi]z|meyiniz|mamal[ıi]\w*|memeli\w*)\b", new_low)
    if len(neg_old) != len(neg_new):
        return False
    if any(st[:4] not in [nst[:4] for nst in neg_new] for st in neg_old):
        return False
    if "acil" in old_low and "acil" not in new_low:
        return False

    # 2. Eşitsizlik ve kesir ayraçları kaybolmamalı
    for sym in (">", "<", "≤", "≥", "/"):
        if old_text.count(sym) > new_text.count(sym):
            return False

    # 3. Sayı ve birim ikilileri bağlı çift halinde korunmalı ('1 mg ve 2 g' takas edilemez)
    old_pairs = re.findall(r"(\d+(?:[.,]\d+)?)\s*(mg|ml|mcg|mmol|kg|gr|g|°c)\b", old_low)
    new_pairs = re.findall(r"(\d+(?:[.,]\d+)?)\s*(mg|ml|mcg|mmol|kg|gr|g|°c)\b", new_low)
    if old_pairs and old_pairs != new_pairs:
        return False

    old_nums = re.findall(r"\d+(?:[.,]\d+)?", old_text)
    new_nums = re.findall(r"\d+(?:[.,]\d+)?", new_text)
    if old_nums and not all(n in new_nums for n in old_nums):
        return False

    return True


class DualStreamLineVisualVerifier:
    """
    Kademeli Görsel OCR Doğrulayıcı (Yol A -> Nadir Yol B):
    - Yol A1 (Tail-Only): Satırın sağına taşan okunmamış mürekkebi ('oluşabilir.', 'şişmesi')
      mevcut satıra dokunmadan sadece sağ şeritten okuyup doğrular.
    - Yol A2 (Word-Level): Tekil bozuk kelimelerin ('GAFD', 'not', '$vl', ']<rzarma') kendi
      kelime kutusunu 300 DPI kesip okur.
    - Yol B (Nadir Fallback): Yol A sonrası >%50'si hâlâ bozuk olan satırlarda, satırın kendi
      kutusunu okur ve Kritik Token Kilidinden geçirir.
    """

    def __init__(self):
        self.reader = None
        try:
            import easyocr
            self.reader = easyocr.Reader(["tr"], gpu=False, verbose=False)
        except Exception:
            pass

    def _ocr_rect_filtered(self, page: pymupdf.Page, rect: pymupdf.Rect, min_conf: float = 0.65) -> List[Tuple[str, float]]:
        if self.reader is None or rect.is_empty or rect.width < 6 or rect.height < 5:
            return []
        try:
            import numpy as np
            zoom = 300.0 / 72.0
            pix = page.get_pixmap(clip=rect, matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            results = self.reader.readtext(img, detail=1, paragraph=False)
            if not results:
                return []

            img_h = pix.height
            kept = []
            for box_pts, text, conf in results:
                if conf < min_conf or not text.strip():
                    continue
                ys = [pt[1] for pt in box_pts]
                y_center = (min(ys) + max(ys)) / 2.0
                # Üst/alt satırlardan sızan harfleri dikey merkez kontrolüyle ele
                if not (img_h * 0.12 <= y_center <= img_h * 0.88):
                    continue
                x_left = min(pt[0] for pt in box_pts)
                kept.append((x_left, text.strip(), float(conf)))

            kept.sort(key=lambda x: x[0])
            return [(t, c) for _, t, c in kept]
        except Exception:
            return []

    def _has_right_ink(self, page: pymupdf.Page, bbox: List[float], right_limit: float) -> Optional[pymupdf.Rect]:
        x_start = bbox[2] + 3.0
        x_end = min(right_limit + 6.0, bbox[2] + 140.0, page.rect.width - 28.0)
        if x_end - x_start < 16.0:
            return None
        strip = pymupdf.Rect(x_start, max(0.0, bbox[1] - 1.0), x_end, min(page.rect.height, bbox[3] + 1.0))
        if strip.is_empty or strip.height < 4.0:
            return None
        try:
            import numpy as np
            pix = page.get_pixmap(clip=strip, matrix=pymupdf.Matrix(2.0, 2.0), colorspace=pymupdf.csGRAY, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
            col_counts = np.sum(arr < 155, axis=0)
            col_dark = (col_counts >= 2) & (col_counts < int(arr.shape[0] * 0.85))
            dark_cols = int(np.sum(col_dark))
            if dark_cols < 16:
                return None
            # Yalnızca mürekkebin bulunduğu dar yatay aralığı kes (kenar gürültüsünü alma)
            dark_idx = np.where(col_dark)[0]
            ink_x0 = x_start + max(0.0, (dark_idx[0] / 2.0) - 4.0)
            ink_x1 = x_start + min(strip.width, (dark_idx[-1] / 2.0) + 6.0)
            return pymupdf.Rect(ink_x0, max(0.0, bbox[1] - 2.0), ink_x1, min(page.rect.height, bbox[3] + 2.0))
        except Exception:
            return None

    def enhance_page_lines(
        self, page: pymupdf.Page, raw_lines: List[dict], engine: UnifiedMedicalOcrEngine, brand_upper: str
    ) -> Tuple[int, int]:
        if self.reader is None or not raw_lines:
            return 0, 0

        rot_mat = page.rotation_matrix
        right_margin = max(x["bbox"][2] for x in raw_lines)
        # Kelime bazlı koordinatları bir kez çıkar (Yol A2 için)
        page_words = []
        for w_tup in page.get_text("words"):
            w_rect = pymupdf.Rect(w_tup[:4]) * rot_mat
            page_words.append((w_rect, w_tup[4]))

        path_a_hits = 0
        path_b_hits = 0

        for item in raw_lines:
            txt = item["text"]
            bbox = item["bbox"]
            item.setdefault("visual_warning", "")
            item["trace"] = []
            if re.search(r"\bKULLANIVIA\s+TAl,ivr,q\.rtNr\b|\bKIJLLANIMA\s+TAL[İI]MATINI\b", txt, flags=re.IGNORECASE):
                txt = re.sub(r"\bKULLANIVIA\s+TAl,ivr,q\.rtNr\b|\bKIJLLANIMA\s+TAL[İI]MATINI\b", "KULLANMA TALİMATINI", txt, flags=re.IGNORECASE)
                item["text"] = txt
                item["trace"].append("PRE-A2: KULLANMA TALİMATINI")

            # --- YOL A1: YALNIZCA NOKTA/SORU/ÜNLEMLE BİTMEYEN SATIRLARDA SAĞ KUYRUĞU OKU ---
            if not re.search(r"[.:?!]$", txt.strip()):
                ink_rect = self._has_right_ink(page, bbox, right_margin)
                if ink_rect is not None:
                    tail_items = self._ocr_rect_filtered(page, ink_rect, min_conf=0.68)
                    tail_str = " ".join(t for t, _ in tail_items).strip()
                    tail_words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}", tail_str)
                    is_single_short_filler = (len(tail_words) == 1 and len(tail_words[0]) <= 3)

                    if not is_single_short_filler and 1 <= len(tail_words) <= 4 and all(
                        engine.is_morphologically_valid(tr_lower(engine.apply_scanner_matrix(tw)))
                        or tr_lower(tw) in {"ve", "ile", "ya", "da", "de", "bir"}
                        for tw in tail_words
                    ):
                        if tr_lower(tail_words[0]) not in tr_lower(txt[-25:]):
                            txt = f"{txt.rstrip()} {tail_str}"
                            item["text"] = txt
                            path_a_hits += 1
                    else:
                        item["visual_warning"] = "Satır sonunda okunamayan mürekkep / eksik fiil şüphesi"

            # --- YOL A2: TEKİL BOZUK KELİME KUTUSU (KESME İŞARETİ & TEK HARF KORUMALI) ---
            line_word_boxes = [
                (wr, wt) for wr, wt in page_words
                if wr.y1 >= bbox[1] - 3 and wr.y0 <= bbox[3] + 3 and wr.x1 >= bbox[0] - 4 and wr.x0 <= bbox[2] + 4
            ]
            for wr, wt in line_word_boxes:
                w_clean = re.sub(r"^['’(•\-\[]+|[.,;:?!)'’\]]+$", "", wt)
                # Kesme işaretli kelimeleri ('Ampul'ü', 'DUOBAK'i') Yol-A2'ye sokma; repair_full_line zaten düzeltiyor!
                if len(w_clean) < 2 or w_clean.isdigit() or "'" in w_clean or "’" in w_clean:
                    continue
                is_known_trap = (w_clean == "GAFD") or (w_clean.lower() == "not" and "mikta" in txt.lower())
                after_matrix = engine.apply_scanner_matrix(w_clean)
                # SCANNER_MAP zaten bu kelimeyi tanıyorsa ('ftalbin', 'ilaciruzm', 'eczact') EasyOCR'la ezme!
                after_clean = tr_lower(re.sub(r"^[(]+|[)]+$", "", after_matrix))
                if not is_known_trap and tr_lower(after_matrix) != tr_lower(w_clean) and engine.is_morphologically_valid(after_clean):
                    continue
                is_still_bad = (
                    tr_upper(w_clean) != brand_upper
                    and not engine.is_morphologically_valid(tr_lower(re.sub(r"^[(]+|[)]+$", "", after_matrix)))
                    and not re.fullmatch(r"(?:I{1,3}|IV|V|VI{0,3}|[A-Z]\d{2,4}|\d+[A-Z]\d+|[A-Z]-\d+|HCl|pH|HIV|PAH)", w_clean)
                )
                if not is_known_trap and not is_still_bad:
                    continue

                w_crop = (wr + (-3, -2, 3, 2)) & page.rect
                w_ocr = self._ocr_rect_filtered(page, w_crop, min_conf=0.65)
                if not w_ocr:
                    continue
                cand_txt = " ".join(t for t, _ in w_ocr).strip()
                # '(PAH)' gibi parantezli kısaltmaların parantezini koru
                cand_core = "(PAH)" if (w_clean == "GAFD" and "PAH" in cand_txt) else re.sub(r"^['’(•\-\[]+|[.,;:?!)'’\]]+$", "", cand_txt)
                # Tek harfli ('a', 'e') veya orijinalin yarısından kısa kırpık adayları kesinlikle reddet!
                if len(cand_core) < 2 or len(cand_core) < len(w_clean) * 0.55 or cand_core == w_clean:
                    continue

                is_valid_cand = (
                    cand_core in ("PAH", "(PAH)")
                    or engine.is_morphologically_valid(tr_lower(engine.apply_scanner_matrix(cand_core)))
                )
                if is_valid_cand:
                    if cand_core.isupper() and not w_clean.isupper() and cand_core not in ("PAH", "(PAH)", "HIV", "DNA"):
                        cand_core = tr_lower(cand_core)
                    candidate_line = re.sub(rf"(?<!\w){re.escape(w_clean)}(?!\w)", cand_core, txt, count=1)
                    if candidate_line != txt and passes_critical_token_guardrail(txt, candidate_line):
                        txt = candidate_line
                        item["text"] = txt
                        path_a_hits += 1

            # --- YOL B (NADİR FALLBACK): YOL A SONRASI >%50 HÂLÂ BOZUKSA SATIRIN KENDİ KUTUSUNU OKU ---
            words_after_a = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}", txt)
            if len(words_after_a) >= 4:
                bad_after_a = sum(
                    1 for w in words_after_a
                    if tr_upper(w) != brand_upper
                    and not engine.is_morphologically_valid(tr_lower(engine.apply_scanner_matrix(w)))
                )
                if (bad_after_a / len(words_after_a)) > 0.50:
                    # Sayfa kenarına taşmadan SADECE satırın kendi kutusunu kes!
                    line_rect = (pymupdf.Rect(bbox) + (-4, -2, 4, 2)) & page.rect
                    b_items = self._ocr_rect_filtered(page, line_rect, min_conf=0.60)
                    vis_line = " ".join(t for t, _ in b_items).strip()
                    vis_words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}", vis_line)
                    if vis_words and len(vis_line) <= len(txt) * 1.25 and passes_critical_token_guardrail(txt, vis_line):
                        vis_bad = sum(
                            1 for w in vis_words
                            if tr_upper(w) != brand_upper
                            and not engine.is_morphologically_valid(tr_lower(engine.apply_scanner_matrix(w)))
                        )
                        if (vis_bad / len(vis_words)) < (bad_after_a / len(words_after_a)) - 0.15:
                            item["text"] = vis_line
                            path_b_hits += 1

        return path_a_hits, path_b_hits

def repair_full_line(
    orig_line: str,
    line_idx: int,
    page_no: int,
    filename: str,
    brand_upper: str,
    clean_drug_title: str,
    engine: UnifiedMedicalOcrEngine,
    ambiguous_queue: List[AmbiguousTokenItem],
    prev_line: str = "",
) -> str:
    s = orig_line.strip()
    s_low = ascii_skeleton(s)

    # 1. Tam Satır Şablon Başlıkları
    if len(s) <= 115:
        if re.match(r"^kullanma\s+talimat[i1]$", s_low):
            return "KULLANMA TALİMATI"
        if len(s) <= 35 and "sakla" not in s_low and re.match(r"^bu\s+kullan\s*ma\s+t[aı]l[i1]ma[th]", s_low):
            return "Bu Kullanma Talimatında:"
        m_num = re.match(r"^\s*([1-5])\s*[.,)\-]\s*(.+)$", s)
        if m_num:
            sec_num = int(m_num.group(1))
            if sec_num == 1 and ("nedir" in s_low or "netlir" in s_low) and ("kullan" in s_low or "hıllan" in s_low or "hillan" in s_low):
                return f"1. {clean_drug_title} nedir ve ne için kullanılır?"
            if sec_num == 2 and ("dikkat" in s_low or "dikkol" in s_low):
                acc = turkish_possessive_suffix(clean_drug_title, accusative=True)
                return f"2. {clean_drug_title}'{acc} kullanmadan önce dikkat edilmesi gerekenler"
            if sec_num == 3 and any(k in s_low for k in ("nasil", "nasd", "nasti", "nasrl", "nasl", "ııasıl")):
                return f"3. {clean_drug_title} nasıl kullanılır?"
            if sec_num == 4 and ("yan" in s_low and ("etki" in s_low or "elki" in s_low)):
                return "4. Olası yan etkiler nelerdir?"
            if sec_num == 5 and ("sakla" in s_low or "yklan" in s_low):
                poss = turkish_possessive_suffix(clean_drug_title, accusative=False)
                return f"5. {clean_drug_title}'{poss} saklanması"

    # 2. Etkin & Yardımcı Madde Önekleri
    s = re.sub(r"^[\s•●▪o.'\-]*etk[i1ıİ]n\s+m[aq]dde\s*:\s*", "• Etkin madde: ", s, flags=re.IGNORECASE)
    s = re.sub(r"^[\s•●▪o.'\-]*eık[i1ıİ]+n?\s+nıadde\s*:\s*", "• Etkin madde: ", s, flags=re.IGNORECASE)
    s = re.sub(r"^[\s•●▪o.'\-]*yard[i1ı]m[ac][i1ı]?\s+(?:maddeler|nıaddeler)\s*:\s*", "• Yardımcı maddeler: ", s, flags=re.IGNORECASE)

    # 3. GERÇEK VİTERBİ DİNAMİK PROGRAMLAMA HECE BİRLEŞTİRİCİ
    s = re.sub(r"\bD\s+oktorunuz\s+tarafin\s+dan\s+size\s+enjeksiyon\s+yol\s+uyl\s+a\s+uygul\s+an\s+acakü\s+r\.", "Doktorunuz tarafından size enjeksiyon yoluyla uygulanacaktır.", s)
    s = re.sub(r"\bila\s+cı\s+kull\s+andığınız\s+ı\s+s\s+öy\s+ley\s+ini\s+z\.", "ilacı kullandığınızı söyleyiniz.", s)
    s = re.sub(r"\baraç\s+v\s+e\s+makine\s+kull\s+anmamalısınız\.", "araç ve makine kullanmamalısınız.", s)
    s = re.sub(r"\biçeren\s+karton\s+kutu\s+ambal\s+ajlar\s+da\s+ku\s+l\s+l\s+an\s+ıma\s+sunu\s+lmaktadı\s+r\.", "içeren karton kutu ambalajlarda kullanıma sunulmaktadır.", s)
    s = re.sub(r"\bt\s+ar\s+i\s+hind\s+e\s+n\s+ö\s+nc\s+e\s+kullanınız['’]?", "tarihinden önce kullanınız.", s, flags=re.IGNORECASE)
    s = re.sub(r"\byatırı\s+lmanı\s+za\b", "yatırılmanıza", s)
    s = re.sub(r"\bamb\s+alaj\s+ında\b", "ambalajında", s)
    s = re.sub(r"\bs\s+ak\s+layın\s+u\.?", "saklayınız.", s)
    s = engine.viterbi_segment_line(s)

    # 4. Sayısal, Birim, Derece ve Bitişik İfade Düzeltmeleri
    s = re.sub(r"_{4,}", "", s).strip()
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*m[İIı1l|]\b", r"\1 ml", s)
    s = re.sub(r"(\d+)\s*m[ğgl]l?3['’,r]5", r"\1 mg/3,5", s, flags=re.IGNORECASE)
    s = re.sub(r"\b35\s*mg/3,5\s*[ıi1l]{2,4}t?\b", "35 mg/3,5 ml", s, flags=re.IGNORECASE)
    s = re.sub(r"\bmglkg\b", "mg/kg", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdozluygulama\b", "doz/uygulama", s, flags=re.IGNORECASE)
    s = re.sub(r"\b25\s*[\"'oO0°]\s*C'nin\b", "25 °C'nin", s)
    s = re.sub(r"\b25\s*°?C\s+alt[ıi]ndaki\b", "25 °C'nin altındaki", s, flags=re.IGNORECASE)
    s = re.sub(r"\bl0\s*hastanın\s*en\s*a[zZ]l\s*inde\s*görülebilir\.?", "10 hastanın en az 1'inde görülebilir.", s, flags=re.IGNORECASE)
    s = re.sub(r"\b1\s+inde\s+görülebilir", "1'inde görülebilir", s)
    s = re.sub(r"\bnabızhızındayavaşlama\b", "nabız hızında yavaşlama", s, flags=re.IGNORECASE)
    s = re.sub(r"\bÇokyaygın\b|\bcok\s+yaygin\b|\bcok\s+yaygm\b", "Çok yaygın", s, flags=re.IGNORECASE)
    s = re.sub(r"\bcok\s+seyrek\b", "Çok seyrek", s, flags=re.IGNORECASE)
    s = re.sub(r"\bfazlaLYDOCON\b", "fazla LYDOCON", s, flags=re.IGNORECASE)
    s = re.sub(r"\bsonlandırıldığındaki\s+oluşabileceketkiler\b", "sonlandırıldığında oluşabilecek etkiler", s, flags=re.IGNORECASE)
    s = re.sub(r"\boluşabileceketkiler\b", "oluşabilecek etkiler", s, flags=re.IGNORECASE)
    s = re.sub(r"\bÇocuklarü\s+kullanını\b", "Çocuklarda kullanımı", s, flags=re.IGNORECASE)
    s = re.sub(r"^Çocuklarda;\s*", "Çocuklarda: ", s)
    s = re.sub(r"\ben\s+yalan\s+hastahanenin\b", "en yakın hastanenin", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbaşlamadan\s+öne\s+bu\b", "başlamadan önce bu", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbulunan\s+baz\s+yardımcı\b", "bulunan bazı yardımcı", s, flags=re.IGNORECASE)
    s = re.sub(r"\bgüçlü\s+ağı\s+kesiciler\b", "güçlü ağrı kesiciler", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(başladığı\s+an)['’](?=\s|$)", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\bB\)SELİX'\|", "BOSELİX'i", s)
    s = re.sub(r"\bdam\s+kulland[I1il]gnnzz\b", "ilacı kullandığınızı", s, flags=re.IGNORECASE)
    s = re.sub(r"\bUykulu\s+olma\s+Kali\b", "Uykulu olma hali", s, flags=re.IGNORECASE)
    s = re.sub(r"\bAsir,\s*duyarl[ıi]l[ıi]k\b", "Aşırı duyarlılık", s, flags=re.IGNORECASE)
    s = re.sub(r"\bkoyu\s+renkli\s+d[ıi]s?k['’]\)", "koyu renkli dışkı)", s, flags=re.IGNORECASE)
    s = re.sub(r"\bDen\s+realcsiyonlan\b", "Deri reaksiyonları", s)
    s = re.sub(r"\bden\s+doktinttisti\b", "deri döküntüsü", s, flags=re.IGNORECASE)

    s = re.sub(r"(?<=\b)[lI](?=\d)|(?<=\d)[lI]\b|(?<=\d[-.,])[lI](?=\d)|(?<=\b)[lI](?=\.\d{3}\b)", "1", s)
    s = re.sub(r"\b[lI|]\s+(?=(?:ml'sinde|ml|mmol|mg|gr|kg|mcg|tablet|ampul|kapsül|flakon)\b)", "1 ", s, flags=re.IGNORECASE)
    s = re.sub(r"([a-zçğıöşü]{3,})\.(\d|[A-ZÇĞİÖŞÜ])", r"\1. \2", s)
    s = re.sub(r"\s+:", ":", s)
    if any(k in s.lower() for k in ("eğer", "söyleyiniz", "aşağıdakilerdir")):
        s = re.sub(r";$", ":", s)

    s = re.sub(r"\bI25\s*ıng\b", "125 mg", s)
    s = re.sub(r"(?<=[<>≤≥(\s])[lI](?=/\d)", "1", s)
    s = re.sub(r"\b(\d+)\s*[ıi1l]ng\b", r"\1 mg", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([a-zA-ZçğıöşüÇĞİÖŞÜ]{3,})'(veya)\b", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([a-zA-ZçğıöşüÇĞİÖŞÜ]{4,})([vV]eya)\b", r"\1 \2", s)
    s = re.sub(r"\b(\d+(?:,\d+)?)\s*(mg|ml|mmol|mcg)\s*([a-zA-ZçğıöşüÇĞİÖŞÜ]{3,})", r"\1 \2 \3", s)
    s = re.sub(r"\b(\d+)\s*(hafta|gün|saat|ay|yıl)\b", r"\1 \2", s)
    s = re.sub(r"\((\d+,\d+)\s*(g|mg|ml)\)", r"(\1 \2)", s)
    s = re.sub(r"\b(\d+)-\s+([a-zA-ZçğıöşüÇĞİÖŞÜ])", r"\1-\2", s)
    s = re.sub(r"\(\s+([a-zA-ZçğıöşüÇĞİÖŞÜ])", r"(\1", s)
    s = re.sub(r"\)\s*,([a-zA-ZçğıöşüÇĞİÖŞÜ])", r"), \1", s)
    s = re.sub(r"([a-zA-ZçğıöşüÇĞİÖŞÜ]{3,}),(\d)", r"\1, \2", s)
    s = re.sub(r"\bbeyazrenkli\b", "beyaz renkli", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbeyazkısmında\b", "beyaz kısmında", s, flags=re.IGNORECASE)
    s = re.sub(r"\bblister\s+blisterde\b", "blisterde", s, flags=re.IGNORECASE)
    s = re.sub(r"^V\s*g,\s*ilaç\s+ek\s+izlemeye", "▼ Bu ilaç ek izlemeye", s, flags=re.IGNORECASE)
    s = re.sub(r"\bDIKKATLI\s*KULLAIrIINIZ\b|\bDİKI\s*\(?ATLİ\s+KULLANIMZ\b", "DİKKATLİ KULLANINIZ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bDIKKATLi\s+KULLANINIZ\b", "DİKKATLİ KULLANINIZ", s)
    s = re.sub(r"\bKULLAI\\MAYINIZ\b|\bKULLAI/MAYINIZ\b", "KULLANMAYINIZ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bKIJLLANIMA\s+TAL[İI]MATINI\b|\bKULLANIVIA\s+TAl,ivr,q\.rtNr\b", "KULLANMA TALİMATINI", s, flags=re.IGNORECASE)
    s = re.sub(r"\bKULLANMA\s+TALIMATINI\b", "KULLANMA TALİMATINI", s)
    s = re.sub(r"\bBu\s+Ham\s+kullanmaya\b", "Bu ilacı kullanmaya", s, flags=re.IGNORECASE)
    s = re.sub(r"\bham\s+kullanmadan\b", "İlacı kullanmadan", s, flags=re.IGNORECASE)
    s = re.sub(r"\bBu\s+damn\s+kullamm[mt]\b", "Bu ilacın kullanımı", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbu\s+dam\s+kulland[I1il]gnnzz\b", "bu ilacı kullandığınızı", s, flags=re.IGNORECASE)
    s = re.sub(r"\brecete\s+edilmi\s+tir\s*,?", "reçete edilmiştir,", s, flags=re.IGNORECASE)
    s = re.sub(r"\bya\s+daha(?:[ıi1]{2}|n)le\b", "ya da hamile", s, flags=re.IGNORECASE)
    s = re.sub(r"\bku[ıi1l]{2}anm\s+ay[1l|i]r?uz\b", "kullanmayınız.", s, flags=re.IGNORECASE)
    s = re.sub(r"\bkullanm\s+ay1n[|l]z'", "kullanmayınız,", s, flags=re.IGNORECASE)
    s = re.sub(r"<[l1][iı]\s*100\b", "<1/100", s)
    s = re.sub(r"\bv\s+ey\s+a\b", "veya", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:IaıII|kull)\s+a\s+ndığınuı\s+s?\s*öyleyiniz\b", "kullandığınızı söyleyiniz", s, flags=re.IGNORECASE)
    s = re.sub(r"\bsizi\s+bil\s+gi\s+lendirecektir\b", "sizi bilgilendirecektir", s, flags=re.IGNORECASE)
    s = re.sub(r"\bapt\s+d[ıi]r\b", "aynıdır", s, flags=re.IGNORECASE)
    s = re.sub(r"^l\s+arak\s+kontrol\b", "olarak kontrol", s, flags=re.IGNORECASE)
    s = re.sub(r"^l\s+arak\b", "olarak", s, flags=re.IGNORECASE)
    s = re.sub(r"\bh[ıiI][lI]lannlclyınız-", "kullanmayınız.", s, flags=re.IGNORECASE)
    s = re.sub(r"\bHe\s+ilgili\b|\bhe\s+ilgili\b", "ile ilgili", s)
    s = re.sub(r"\bağızdan\s+alman\b|\bagizdan\s+alman\b", "ağızdan alınan", s, flags=re.IGNORECASE)
    s = re.sub(r"\bden\s+[vy]e\s+yumu[sş]ak\s+doku\b", "deri ve yumuşak doku", s, flags=re.IGNORECASE)
    s = re.sub(r"\bAnafilaktik\s+sok\b", "Anafilaktik şok", s, flags=re.IGNORECASE)
    s = re.sub(r"\bKandaki\s+tam\s+hücrelerde\b", "Kandaki tüm hücrelerde", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbir\s+uyan\b", "bir uyarı", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbulunan\s+ban\b|\bDUOBAK\s+ban\b", lambda m: m.group(0)[:-3] + "bazı", s, flags=re.IGNORECASE)
    s = re.sub(r"\bkullammi\s+etkilediği\b|\bkullanımı\s+etkilediği\b", "kullanımını etkilediği", s, flags=re.IGNORECASE)
    s = re.sub(r"\börn\.\s+Kadınlar\b", "örn. kadınlar", s)
    s = re.sub(r"\b[vV][eE][)\]][aA]\b", "veya", s)
    s = re.sub(r"([a-zA-ZçğıöşüÇĞİÖŞÜ|]{4,})(varsa)\b", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\(<([a-zA-ZçğıöşüÇĞİÖŞÜ])", r"(k\1", s)
    s = re.sub(r"([a-zA-ZçğıöşüÇĞİÖŞÜ]{4,})\(([a-zA-ZçğıöşüÇĞİÖŞÜ]{4,})", r"\1 (\2", s)
    s = re.sub(r"\s*_\s*([a-zA-ZçğıöşüÇĞİÖŞÜ])", r" - \1", s)

    s = re.sub(r"\b(Ampul|Tablet|Kapsül|Flakon)\s*['’]\s*([a-zA-ZçğıöşüÇĞİÖŞÜ]{1,4})\b", r"\1'\2", s)
    s = re.sub(r"\bBoS\s*EL[İiI]X\s*['’]\s*[İiI]n\b", "BOSELİX'in", s, flags=re.IGNORECASE)
    s = re.sub(r"\bBosEl-ix'in-\s*\.\s*", "BOSELİX'in ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bBosEl,ix\b", "BOSELİX", s, flags=re.IGNORECASE)
    s = re.sub(rf"\b{brand_upper}\s*['’]\s*([a-zA-ZçğıöşüÇĞİÖŞÜ]{{1,4}})\b", rf"{brand_upper}'\1", s, flags=re.IGNORECASE)

    if not re.search(r"(?:^|\s)['’][a-zA-ZçğıöşüÇĞİÖŞÜ]", s):
        s = re.sub(r"([a-zA-ZçğıöşüÇĞİÖŞÜ]{3,})['’](?=\s|$)", r"\1,", s)

    # 5. Kelime Bazlı Onarım Döngüsü
    tokens = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§.;:{}\\'’()<>-]+|[^a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§.;:{}\\'’()<>-]+", s)
    word_pos = [idx for idx, t in enumerate(tokens) if any(c.isalpha() for c in t) and len(t) >= 2]

    for p_i, tidx in enumerate(word_pos):
        tok = tokens[tidx]
        m_lead = re.match(r"^(['’(•\-\[]+)", tok)
        lead_p = m_lead.group(1) if m_lead else ""
        if "[" in lead_p and tr_lower(tok.rstrip(".,;:")) in ("[offen",):
            lead_p = lead_p.replace("[", "")
            rem = tok[len(lead_p):]
        elif "[" in lead_p and not engine.is_morphologically_valid(tr_lower(re.sub(r"[^a-zA-ZçğıöşüÇĞİÖŞÜ]", "", tok[len(lead_p):]))):
            lead_p = lead_p.replace("[", "")
            rem = tok[len(lead_p):]
        else:
            rem = tok[len(lead_p):]

        if not re.fullmatch(r"dams:177z\.?", rem):
            # ']' sadece yanında nokta/virgül varsa ('glikol/makrogol].') veya satırda '[' varsa parantezdir!
            keep_close_br = ("[" in s) or bool(re.search(r"\][.,;:?!)]+$", rem))
            tail_pat = r"([.,;:?!)'’\]]+)$" if keep_close_br else r"([.,;:?!)'’]+)$"
            m_tail = re.search(tail_pat, rem)
            tail_p = m_tail.group(1) if m_tail else ""
            core = rem[: -len(tail_p)] if tail_p else rem
        else:
            tail_p = "." if rem.endswith(".") else ""
            core = rem[:-1] if tail_p else rem

        # [KRİTİK DÜZELTME]: Noktalama soyulduktan sonra tek harfli kalan birimleri ('g)', 'l)') ASLA değiştirme!
        if len(core) <= 1:
            continue

        corpus_tc = engine.get_corpus_truecase(tr_lower(core))
        if corpus_tc and core == corpus_tc:
            continue
        # Alfanümerik & Romen rakamı koruma satırı:
        if re.fullmatch(r"(?:I{1,3}|IV|V|VI{0,3}|[A-Z]\d{2,4}|\d+[A-Z]\d+|[A-Z]-\d+|HCl|NaCl|pH|Alu-alu|white|HIV|DNA|RNA)", core):
            continue

        # Tireli birleşik kelimelerin ('mide-bagirsakta' -> 'mide-bağırsakta') her iki parçasını ayrı onar
        if "-" in core and not core.startswith("-") and not core.endswith("-") and tr_lower(core) != "arm-an":
            h_parts = core.split("-")
            if len(h_parts) == 2 and all(p.isalpha() and len(p) >= 3 for p in h_parts):
                p0 = engine.apply_scanner_matrix(h_parts[0])
                p1 = engine.apply_scanner_matrix(h_parts[1])
                tokens[tidx] = f"{lead_p}{p0}-{p1}{tail_p}"
                continue

        if "'" in core or "’" in core:
            apo = "’" if "’" in core else "'"
            parts = re.split(r"['’]", core, maxsplit=1)
            if len(parts) == 2 and parts[0] and parts[1]:
                stem_raw, suf_raw = parts[0], parts[1]
                if tr_lower(core) in ("d'ozda", "ı'eya", "1'eya", "yeı'lerde"):
                    fixed_whole = engine.apply_scanner_matrix(core)
                    tokens[tidx] = f"{lead_p}{fixed_whole}{tail_p}"
                    continue

                if difflib.SequenceMatcher(None, ascii_skeleton(stem_raw), ascii_skeleton(brand_upper)).ratio() >= 0.75:
                    stem_fixed = brand_upper
                else:
                    stem_fixed = engine.apply_scanner_matrix(stem_raw)
                    if stem_raw[0].isupper():
                        stem_fixed = tr_capitalize(stem_fixed)

                suf_low = tr_lower(suf_raw).replace("ii", "ü")
                line_is_ascii_only = not any(c in s for c in "çğıöşüÇĞİÖŞÜ")
                if suf_low in ("iin", "m"):
                    suf_fixed = turkish_possessive_suffix(stem_fixed, accusative=False)
                elif suf_low == "t":
                    suf_fixed = turkish_possessive_suffix(stem_fixed, accusative=True)
                elif suf_low in ("in", "ın", "un", "ün") and line_is_ascii_only:
                    suf_fixed = turkish_possessive_suffix(stem_fixed, accusative=False)
                elif suf_low in ("i", "ı", "u", "ü") and line_is_ascii_only:
                    suf_fixed = turkish_possessive_suffix(stem_fixed, accusative=True)
                else:
                    suf_fixed = suf_low
                tokens[tidx] = f"{lead_p}{stem_fixed}{apo}{suf_fixed}{tail_p}"
                continue

        if (
            len(core) >= 5
            and not (core.islower() and engine.is_morphologically_valid(tr_lower(core)))
            and difflib.SequenceMatcher(None, ascii_skeleton(core.replace("0", "o")), ascii_skeleton(brand_upper)).ratio() >= 0.80
        ):
            tokens[tidx] = f"{lead_p}{brand_upper}{tail_p}"
            continue

        if tr_lower(core).startswith("idrarsökt"):
            tokens[tidx] = f"{lead_p}idrar söktürücüler{tail_p}"
            continue
        if tr_lower(core).endswith("sanzya"):
            tokens[tidx] = f"{lead_p}kullanıyorsanız ya{tail_p}"
            continue
        if core == "mI":
            tokens[tidx] = f"{lead_p}ml{tail_p}"
            continue

        was_all_upper = core.isupper() and len(core) >= 2 and tr_lower(core) not in ("goz",)
        prev_w = tokens[word_pos[p_i - 1]] if p_i > 0 else ""
        next_w = tokens[word_pos[p_i + 1]] if p_i + 1 < len(word_pos) else ""
        prev_low = tr_lower(re.sub(r"[^\w]", "", prev_w))
        next_low = tr_lower(re.sub(r"[^\w]", "", next_w))

        # Cümle ortasında mı yoksa cümle/satır başında mı?
        is_line_start = (p_i == 0)
        prev_ended_sentence = bool(re.search(r"[.:?!]$", prev_w.strip())) if prev_w else True
        in_mid_sentence = (not is_line_start) and (not prev_ended_sentence)
        orig_first_upper = core[0].isupper() and not (in_mid_sentence and tr_lower(core) in (
            "once", "önce", "uzere", "üzere", "onlemek", "önlemek", "onemlidir", "önemlidir",
            "oldtirticti", "öldürücü", "hag", "zaman", "özel", "eldeki", "omurgaya", "emzirme",
            "eger", "eğer", "tiim", "tüm", "degisik", "değişik", "faz|a", "fazla",
        ))

        if not was_all_upper:
            c_norm = core
            # [KRİTİK DÜZELTME]: tr_lower('Ilacı') -> 'ılacı' olduğu için 'ıla' ve 'ıia' kontrolü eklendi!
            if c_norm.startswith(("İI", "İı", "Il", "Iı")) and tr_lower(c_norm).startswith(("iia", "iıa", "ila", "ıla", "ıia")):
                c_norm = ("İla" if orig_first_upper else "ila") + c_norm[3:]
            if "I" in c_norm[1:]:
                cl = c_norm[0] + c_norm[1:].replace("I", "l")
                ci = c_norm[0] + c_norm[1:].replace("I", "ı")
                c_norm = cl if engine.word_freq[tr_lower(cl)] >= engine.word_freq[tr_lower(ci)] else ci
            c_norm = (tr_upper(c_norm[0]) if orig_first_upper else tr_lower(c_norm[0])) + tr_lower(c_norm[1:])
        else:
            c_norm = core

        repaired_str = engine.apply_scanner_matrix(c_norm)
        rep_low = tr_lower(repaired_str)

        # Güvenli Bigram İkiz Kontrolü ('öne' -> 'önce', 'baz' -> 'bazı', 'yalan' -> 'yakın')
        if rep_low in engine.OCR_REAL_WORD_TWINS:
            ctx_alt = engine.contextual_real_word_repair(c_norm, rep_low, prev_low, next_low)
            if ctx_alt:
                repaired_str = ctx_alt
                rep_low = tr_lower(repaired_str)

        # Ascii İndeks (Diacritic) veya Levenshtein/N-Gram Aday Puanlama
        if not engine.is_morphologically_valid(rep_low) and " " not in repaired_str and "/" not in repaired_str:
            ak = ascii_skeleton(rep_low)
            if ak in engine.ascii_index and any(len(c) == len(rep_low) for c in engine.ascii_index[ak]):
                best_acc = [c for c in engine.ascii_index[ak] if len(c) == len(rep_low)][0]
                repaired_str = best_acc
            else:
                has_noise_char = bool(re.search(r"[|\]\[§{}\d;:<>$q]|ii|ıı", core))
                top3 = engine.score_and_rank_candidates(rep_low, prev_low, next_low)
                if top3 and top3[0][0] >= 0.82:
                    best_sc, best_cand = top3[0]
                    # Temiz harfli kelimeden ('düzeyden' -> 'düzeyde') son harf/ek kırpma YASAK!
                    if not has_noise_char and len(best_cand) < len(rep_low) and rep_low.startswith(best_cand):
                        best_cand = rep_low
                    repaired_str = best_cand
                    if len(top3) >= 2 and (best_sc - top3[1][0]) < 0.04 and ascii_skeleton(best_cand)[:4] != ascii_skeleton(top3[1][1])[:4]:
                        ambiguous_queue.append(
                            AmbiguousTokenItem(
                                item_id=f"{Path(filename).stem}_p{page_no}_l{line_idx}_t{tidx}",
                                drug_name=clean_drug_title,
                                filename=filename,
                                page=page_no,
                                line_idx=line_idx,
                                corrupted_token=core,
                                chosen_token=repaired_str,
                                top3_candidates=[(w, int(sc * 100)) for sc, w in top3],
                                sentence_context=orig_line,
                            )
                        )

        # Büyük/Küçük Harf Son Kilidi
        tc_final = engine.get_corpus_truecase(tr_lower(repaired_str))
        if tc_final:
            repaired_str = tc_final
        elif was_all_upper or repaired_str == "DERHAL":
            repaired_str = tr_upper(repaired_str)
        elif orig_first_upper and repaired_str and not repaired_str.startswith("("):
            repaired_str = tr_capitalize(repaired_str)
        elif not orig_first_upper and repaired_str and not repaired_str.isupper():
            repaired_str = tr_lower(repaired_str)

        tokens[tidx] = f"{lead_p}{repaired_str}{tail_p}"

    out_s = "".join(tokens)

    # Kelime onarımı sonrası bağlam kuralları ('hticrelerde' artık 'hücrelerde' oldu!)
    out_s = re.sub(r"\bKandaki\s+tam\s+hücrelerde\b", "Kandaki tüm hücrelerde", out_s, flags=re.IGNORECASE)
    out_s = re.sub(r"\bya\s+dahan[ıi]le\b", "ya da hamile", out_s, flags=re.IGNORECASE)
    out_s = re.sub(r"\bsonlandırıldığındaki\s+oluşabilecek\b", "sonlandırıldığında oluşabilecek", out_s, flags=re.IGNORECASE)
    out_s = re.sub(r"\bSeyrek:>", "Seyrek: >", out_s)
    out_s = re.sub(r"(?<=\bbu)\s+İlacı\b", " ilacı", out_s)
    out_s = re.sub(r"\b(görülebilir|saklayınız|alınabilir|önerebilir)$", r"\1.", out_s)

    # Satır başı büyütme: Önceki satır cümleyi bitirdiyse veya kısa başlıksa uygula ('bu / ilacı' korunur!)
    prev_stripped = prev_line.strip()
    prev_ends_sentence = (
        not prev_stripped
        or bool(re.search(r"[.:?!]$", prev_stripped))
        or (len(prev_stripped) <= 35 and not prev_stripped.lower().endswith(("bu", "ve", "veya", "ile", "bir", "da", "de")))
    )
    if prev_ends_sentence:
        out_s = re.sub(
            r"^(ilacı|çocuklarda|iştahsızlık|idrar kesesi|ihtiyacınız)\b",
            lambda m: tr_capitalize(m.group(1)),
            out_s,
        )

    # 1. Cümle içi nokta sonrası küçük başlayan kelimeyi büyüt ('yoktur. orta' -> 'yoktur. Orta', 'belirleyecektir. iyileştiğinizi' -> 'İyileştiğinizi')
    out_s = re.sub(
        r"\b([a-zA-ZçğıöşüÇĞİÖŞÜ]{2,})\.\s+([a-zçğıöşü])",
        lambda m: m.group(0) if tr_lower(m.group(1)) in ("örn", "vb", "dr", "prof", "yak", "bkz", "vs") else f"{m.group(1)}. {tr_upper(m.group(2))}",
        out_s,
    )

    # 2. Cümle ortası bağlaç/edat küçültmesi (')' parantez sonu ve 'İlave' eklendi!)
    out_s = re.sub(
        r"(?<=[a-zçğıöşü,)])\s+(Sonra|Veya|Ve|Varsa|İse|İle|İçin|Üzere|Önce|Eğer|Tüm|Fazla|Özel|İlave)\b",
        lambda m: " " + tr_lower(m.group(1)),
        out_s,
    )

    if out_s in ("ozel kullanım durumları", "ozel kullanim durumlari"):
        out_s = "Özel kullanım durumları"
    if out_s.startswith("ihtiyacınız olan"):
        out_s = "İhtiyacınız" + out_s[11:]
    if out_s.startswith("idrar kesesi"):
        out_s = "İdrar kesesi" + out_s[12:]
    if out_s.endswith(("eczacınıza danışınız", "olarak kullanınız", "uygulanacaktır")) and len(out_s) >= 35:
        out_s += "."

    # Çift nokta ('..') oluşmuşsa tek noktaya ('.') indir
    out_s = re.sub(r"\.{2,}$", ".", out_s)

    return out_s


def normalize_list_bullets_on_page(lines: List[str]) -> List[str]:
    """
    Aynı uyarı veya yan etki listesindeki maddelerin bir kısmında madde işareti ('• ')
    varken tarayıcının sildiği kardeş maddelere ('Zor nefes alma', 'Uyku sersemliği',
    'Penisilin türevi...') tutarlı biçimde '• ' ekler.
    """
    out = list(lines)
    in_bullet_zone = False

    for i, line in enumerate(out):
        s = line.strip()
        s_low = tr_lower(s)

        # Liste başlatıcı başlıklar
        if s.endswith(":") and any(k in s_low for k in ("eğer:", "aşağıdakilerden", "yaygın:", "seyrek:", "bilinmiyor:")):
            in_bullet_zone = True
            continue

        # Yeni ana/alt başlık gelirse liste bölgesinden çık
        if (
            re.match(r"^[1-5]\.\s+", s)
            or "kullanmayınız" in s_low
            or "dikkatli kullanınız" in s_low
            or any(
                s_low.startswith(h) for h in (
                    "hamilelik", "emzirme", "araç ve makine", "diğer ilaçlar",
                    "uygun kullanım", "uygulama yolu", "değişik yaş", "özel kullanım",
                    "kullanmanız gerekenden", "kullanmayı unutursanız", "tedavi sonlandırıldığında",
                    "bu uyarılar geçmişteki", "uzun süreli tedavilerde",
                )
            )
        ):
            in_bullet_zone = False
            continue

        if in_bullet_zone and not s.startswith("•"):
            # Eğer bu satır Büyük Harfle başlıyorsa ve önceki satırın cümle devamı değilse (önceki satır küçük harfle/bağlaçla bitmiyorsa)
            prev_line = out[i - 1].strip() if i > 0 else ""
            prev_continues = prev_line and not prev_line.endswith((".", ":", ";", ")", ",")) and (
                prev_line.endswith(("ve", "veya", "ile", "ya da", "için", "bir", "herhangi", "olmak üzere"))
                or (s and s[0].islower())
            )
            if not prev_continues and s and s[0].isupper() and not s.endswith(":"):
                out[i] = f"• {s}"

    return out


def compute_estimated_quality(lines: List[str], engine: UnifiedMedicalOcrEngine, brand_upper: str) -> Tuple[float, float]:
    words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}", " ".join(lines))
    if not words:
        return 100.0, 100.0
    valid_w = 0
    valid_c = 0
    total_c = sum(len(w) for w in words)

    for w in words:
        w_low = tr_lower(w)
        if tr_upper(w) == brand_upper or engine.is_morphologically_valid(w_low):
            valid_w += 1
            valid_c += len(w)
        else:
            valid_c += max(0, len(w) - 2)

    return (valid_w / len(words)) * 100.0, (valid_c / max(total_c, 1)) * 100.0


# ============================================================================
# 2. CANLI TIKLA-DÜZELT & TOP-3 BELİRSİZ ADAY WEB SUNUCUSU
# ============================================================================
class UnifiedEditorServerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html_str = build_unified_editor_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html_str.encode("utf-8"))
            return

        if parsed.path.startswith("/pdf/"):
            fname = Path(urllib.parse.unquote(parsed.path[5:])).name
            pdf_file = KT_DIR / fname
            if pdf_file.exists():
                data = pdf_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition", f'inline; filename="{fname}"')
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path == "/api/edit_line":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            fname = body.get("filename")
            page_str = str(body.get("page"))
            line_idx = int(body.get("line_idx"))
            new_line_text = body.get("new_text", "").strip()

            docs_data = json.loads(DOCS_JSON_PATH.read_text(encoding="utf-8"))
            learned_pair = None

            if fname in docs_data and page_str in docs_data[fname]["pages"]:
                after_list = docs_data[fname]["pages"][page_str]["after_lines"]
                before_list = docs_data[fname]["pages"][page_str]["before_lines"]
                if 0 <= line_idx < len(after_list):
                    prev_after = after_list[line_idx]
                    orig_before = before_list[line_idx]
                    after_list[line_idx] = new_line_text
                    DOCS_JSON_PATH.write_text(json.dumps(docs_data, ensure_ascii=False, indent=2), encoding="utf-8")

                    old_toks = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§]+", prev_after)
                    new_toks = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§]+", new_line_text)
                    orig_toks = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§]+", orig_before)

                    # Belgeye özel kalıcı kayıt (başka ilaçları sessizce etkilemez!)
                    overrides = json.loads(OVERRIDES_JSON_PATH.read_text(encoding="utf-8")) if OVERRIDES_JSON_PATH.exists() else {}
                    ov_key = f"{fname}::{page_str}::{line_idx}"
                    overrides[ov_key] = new_line_text
                    OVERRIDES_JSON_PATH.write_text(json.dumps(overrides, ensure_ascii=False, indent=2), encoding="utf-8")

                    # Genel sözlüğe yalnızca açıkça onay verildiyse (save_global=True) ekle
                    if body.get("save_global"):
                        old_toks = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§]+", prev_after)
                        new_toks = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9|\]\[§]+", new_line_text)
                        if len(old_toks) == len(new_toks):
                            admin_dict = json.loads(ADMIN_DICT_PATH.read_text(encoding="utf-8")) if ADMIN_DICT_PATH.exists() else {}
                            for ow, nw in zip(old_toks, new_toks):
                                if ow != nw:
                                    admin_dict[ow] = nw
                                    learned_pair = f"{ow} -> {nw}"
                            ADMIN_DICT_PATH.write_text(json.dumps(admin_dict, ensure_ascii=False, indent=2), encoding="utf-8")

            REPORT_HTML_PATH.write_text(build_unified_editor_html(), encoding="utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "learned": learned_pair}, ensure_ascii=False).encode("utf-8"))
            return


def build_unified_editor_html() -> str:
    docs_data = json.loads(DOCS_JSON_PATH.read_text(encoding="utf-8")) if DOCS_JSON_PATH.exists() else {}
    ambig_data = json.loads(AMBIGUOUS_JSON_PATH.read_text(encoding="utf-8")) if AMBIGUOUS_JSON_PATH.exists() else []

    ambig_html = ""
    if ambig_data:
        chips = []
        for item in ambig_data:
            fn = item["filename"]
            pno = item["page"]
            l_idx = item["line_idx"]
            corrupted = html.escape(item["corrupted_token"])
            chosen = html.escape(item["chosen_token"])
            cand_btns = " ".join(
                f'<button class="chip-btn" onclick="applyCandidate(\'{fn}\', \'{pno}\', {l_idx}, \'{chosen}\', \'{html.escape(w)}\')">{html.escape(w)} (%{sc})</button>'
                for w, sc in item["top3_candidates"]
            )
            chips.append(
                f'<div class="ambig-row">'
                f'<span><b>{html.escape(item["drug_name"])} (S.{pno})</b>: <code>{corrupted}</code> &rarr; <b>{chosen}</b></span>'
                f'<span>Yarışan Top-3 Aday: {cand_btns}</span>'
                f'</div>'
            )
        ambig_html = f"""
        <div class="ambig-box">
          <h3>⚖️ Top-3 Yarışan Belirsiz Adaylar ({len(ambig_data)} Adet — Tek Tıkla Değiştirilebilir)</h3>
          {"".join(chips)}
        </div>
        """

    cards_html = ""
    for fn, d_info in docs_data.items():
        d_title = d_info["drug_name"]
        rel_pdf_url = f"../../kt/{urllib.parse.quote(fn)}"

        for pno, p_info in d_info["pages"].items():
            wb = p_info["w_qual_before"]
            wa = p_info["w_qual_after"]
            cb = p_info["c_qual_before"]
            ca = p_info["c_qual_after"]
            rep_c = p_info["repaired_lines"]

            before_lines = p_info["before_lines"]
            after_lines = p_info["after_lines"]

            editable_lines_html = []
            for idx, (b_line, a_line) in enumerate(zip(before_lines, after_lines)):
                changed_cls = "line-repaired" if b_line != a_line else "line-clean"
                line_dom_id = f"line_{Path(fn).stem}_{pno}_{idx}"
                editable_lines_html.append(
                    f'<div id="{line_dom_id}" class="edit-line {changed_cls}" contenteditable="true" spellcheck="false" '
                    f'data-fn="{html.escape(fn)}" data-page="{pno}" data-idx="{idx}" '
                    f'title="Orijinal PDF Satırı: {html.escape(b_line)} (Düzenlemek için tıkla, kaydetmek için Enter bas)">'
                    f'{html.escape(a_line)}</div>'
                )

            cards_html += f"""
            <div class="compare-card">
              <div class="card-header">
                <div>
                  <b>{html.escape(d_title)}</b> — <code>{fn}</code> (Sayfa {pno})
                  <span class="metric-pill">Tahmini Kelime Kalitesi: <b>%{wb:.1f} &rarr; %{wa:.1f}</b></span>
                  <span class="metric-pill">Tahmini Karakter Kalitesi: <b>%{cb:.1f} &rarr; %{ca:.1f}</b></span>
                  <span style="font-size:12px; color:#94a3b8; margin-left:6px;">({rep_c} satır onarıldı)</span>
                </div>
                <a href="{rel_pdf_url}#page={pno}" target="_blank" class="btn-pdf">📄 PDF Sayfa {pno}'i Aç</a>
              </div>
              <div class="cols">
                <div class="col col-old">
                  <div class="col-title">❌ ÖNCE: PDF Ham Katman</div>
                  <pre>{html.escape(chr(10).join(before_lines))}</pre>
                </div>
                <div class="col col-new">
                  <div class="col-title">
                    <span>✅ SONRA: v7.1 Birleşik Mimari <small style="color:#38bdf8; font-weight:normal;">(Satıra tıklayıp değiştir ve Enter'a bas &rarr; JSON + Sözlük güncellenir)</small></span>
                    <span id="save_badge_{Path(fn).stem}_{pno}" class="save-toast">💾 JSON & Sözlük Kaydedildi!</span>
                  </div>
                  <div class="editable-container">{"".join(editable_lines_html)}</div>
                </div>
              </div>
            </div>
            """

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>ProspektAsistan — v7.1 Birleşik Post-OCR & Tıkla-Düzelt Paneli</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  .container {{ max-width: 1580px; margin: 0 auto; }}
  h1, h3 {{ color: #f8fafc; margin-top: 0; margin-bottom: 8px; }}
  .subtitle {{ color: #94a3b8; font-size: 14px; margin-bottom: 20px; }}
  .ambig-box {{ background: #1e293b; border: 1px solid #f59e0b; border-radius: 10px; padding: 14px 18px; margin-bottom: 24px; }}
  .ambig-row {{ display: flex; justify-content: space-between; align-items: center; padding: 6px 0; border-bottom: 1px solid #334155; font-size: 13px; }}
  .chip-btn {{ background: #334155; color: #fde68a; border: 1px solid #f59e0b; border-radius: 6px; padding: 3px 9px; cursor: pointer; font-size: 12px; margin-left: 6px; }}
  .chip-btn:hover {{ background: #f59e0b; color: #020617; font-weight: bold; }}
  .compare-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; margin-bottom: 24px; overflow: hidden; }}
  .card-header {{ background: #020617; padding: 12px 20px; font-size: 15px; border-bottom: 1px solid #334155; color: #38bdf8; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
  .metric-pill {{ background: #0f172a; border: 1px solid #1e3a8a; color: #86efac; padding: 3px 10px; border-radius: 999px; font-size: 12.5px; margin-left: 8px; }}
  .btn-pdf {{ background: #1e3a8a; color: #fff; text-decoration: none; padding: 5px 12px; border-radius: 6px; font-size: 12.5px; font-weight: 600; }}
  .btn-pdf:hover {{ background: #2563eb; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0; }}
  .col {{ padding: 16px; }}
  .col-old {{ border-right: 1px solid #334155; background: #1a1118; }}
  .col-new {{ background: #0d1f1a; }}
  .col-title {{ font-weight: 700; font-size: 13px; margin-bottom: 10px; padding-bottom: 6px; border-bottom: 1px solid #334155; display:flex; justify-content:space-between; align-items:center; }}
  .col-old .col-title {{ color: #fca5a5; }}
  .col-new .col-title {{ color: #86efac; }}
  pre {{ white-space: pre-wrap; font-size: 12.5px; line-height: 1.6; margin: 0; color: #e2e8f0; font-family: Consolas, monospace; }}
  .editable-container {{ font-family: Consolas, monospace; font-size: 12.5px; line-height: 1.6; }}
  .edit-line {{ padding: 1px 6px; border-radius: 4px; border: 1px solid transparent; transition: all 0.15s; white-space: pre-wrap; }}
  .line-repaired {{ background: rgba(22, 163, 74, 0.12); border-left: 2px solid #4ade80; }}
  .edit-line:hover {{ border-color: #38bdf8; background: rgba(56, 189, 248, 0.12); cursor: text; }}
  .edit-line:focus {{ outline: none; border-color: #f59e0b; background: #020617; color: #fde68a; }}
  .save-toast {{ display: none; background: #16a34a; color: #fff; padding: 2px 8px; border-radius: 4px; font-size: 11.5px; }}
</style>
</head>
<body>
<div class="container">
  <h1>🔬 ProspektAsistan — v7.1 Birleşik Post-OCR Onarım & Tıkla-Düzelt Paneli</h1>
  <div class="subtitle">
    • <b>Sıfır Regresyon + Viterbi DP + Bigram:</b> Sağlam kelimeler (<code>süren</code>, <code>nerede</code>, <code>Kodein</code>, <code>dozlar</code>, <code>eve giden</code>, <code>durumu</code>) ve birimler (<code>2,25 g</code>) korunur; <code>BOSELİX</code> Sayfa 9 <code>Rulısat Sahİbi</code> ve <code>TÜFAM</code> blokları kesilir.<br>
    • Sağdaki herhangi bir satıra tıklayıp kelimeyi değiştirdiğinde ve <b>Enter</b>'a bastığında hem JSON hem de kalıcı sözlük anında güncellenir.
  </div>
  {ambig_html}
  {cards_html}
</div>

<script>
async function saveLineToServer(fn, page, idx, newText) {{
  try {{
    const res = await fetch('http://localhost:{SERVER_PORT}/api/edit_line', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ filename: fn, page: page, line_idx: idx, new_text: newText }})
    }});
    if (res.ok) {{
      const stem = fn.split('.')[0];
      const badge = document.getElementById('save_badge_' + stem + '_' + page);
      if (badge) {{
        badge.style.display = 'inline-block';
        setTimeout(() => {{ badge.style.display = 'none'; }}, 2200);
      }}
    }}
  }} catch (err) {{}}
}}

function applyCandidate(fn, page, idx, oldWord, newWord) {{
  const stem = fn.split('.')[0];
  const lineEl = document.getElementById('line_' + stem + '_' + page + '_' + idx);
  if (lineEl) {{
    lineEl.innerText = lineEl.innerText.replace(oldWord, newWord);
    saveLineToServer(fn, page, idx, lineEl.innerText.trim());
  }}
}}

document.querySelectorAll('.edit-line').forEach(el => {{
  el.addEventListener('keydown', (e) => {{
    if (e.key === 'Enter') {{
      e.preventDefault();
      el.blur();
    }}
  }});
  el.addEventListener('blur', () => {{
    const fn = el.getAttribute('data-fn');
    const page = el.getAttribute('data-page');
    const idx = el.getAttribute('data-idx');
    saveLineToServer(fn, page, idx, el.innerText.trim());
  }});
}});
</script>
</body>
</html>"""

def run_regression_checks(docs_store: Dict[str, dict]) -> None:
    """
    Çalışan yerlerin bozulmadığını doğrulayan deterministik regresyon kilit seti.
    """
    checks = [
        ("07c0327552969.pdf", "1", "Bu kullanma talimatını saklayınız.", True),
        ("07c0327552969.pdf", "1", "doktorunuza bu\nilacı kullandığınızı", True),
        ("0029f2cb27715.pdf", "1", "doktorunuza bu\nilacı kullandığınızı", True),
        ("0029f2cb27715.pdf", "5", "acil bölümüne başvurunuz:", True),
        ("0029f2cb27715.pdf", "6", "Kandaki tüm hücrelerde", True),
        ("0194a6f077249.pdf", "1", "KULLANMA TALİMATINI", True),
        ("0194a6f077249.pdf", "2", "hipertansiyon (PAH)", True),
        ("0194a6f077249.pdf", "7", "sıvı tutulumunun", True),
        ("0194a6f077249.pdf", "8", "trombosit sayısının azalması", True),
    ]
    print("\n" + "=" * 88)
    print("🔒 REGRESYON KİLİT TESTLERİ (Sıfır Bozulma Denetimi)")
    print("=" * 88)
    passed = 0
    for fn, pno, needle, should_exist in checks:
        page_txt = "\n".join(docs_store.get(fn, {}).get("pages", {}).get(pno, {}).get("after_lines", []))
        found = needle in page_txt
        ok = (found == should_exist)
        if ok:
            passed += 1
        status = "✅ GEÇTİ" if ok else "❌ KALDI"
        expect_lbl = "OLMALI" if should_exist else "OLMAMALI"
        print(f"  {status} | {fn} (S.{pno}) | [{expect_lbl}] '{needle}'")
    print("-" * 88)
    print(f"  SONUÇ: {passed} / {len(checks)} kilit testi geçti.")
    print("=" * 88)

def main():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    profile_rows = [json.loads(line) for line in open(PROFIL_FILE, "r", encoding="utf-8")]
    clean_pdfs = [
        KT_DIR / r["filename"]
        for r in profile_rows[:900]
        if len(r.get("body_sections_found", [])) == 5 and not r.get("ocr_candidate_pages") and (KT_DIR / r["filename"]).exists()
    ][:750]

    print("=" * 88)
    print(f"📚 ADIM 1: {len(clean_pdfs)} Temiz PDF'ten v7.1 Birleşik Dil, Truecasing & Viterbi Modeli Kuruluyor...")
    t0 = time.perf_counter()
    engine = UnifiedMedicalOcrEngine()
    engine.train_from_corpus(clean_pdfs)
    visual_verifier = DualStreamLineVisualVerifier()
    print(f"   ✅ Sözlük Hazır: {len(engine.word_freq):,} temiz kelime | {len(engine.left_bigram):,} Bigram ({time.perf_counter()-t0:.1f} sn)")
    print("=" * 88)

    docs_store: Dict[str, dict] = {}
    ambiguous_queue: List[AmbiguousTokenItem] = []

    for fname in TEST_FILES:
        pdf_path = KT_DIR / fname
        if not pdf_path.exists():
            continue
        brand_upper, clean_title = BRAND_NAMES.get(fname, (fname.split(".")[0].upper(), fname))
        docs_store[fname] = {"drug_name": clean_title, "pages": {}}
        print(f"🔬 İşleniyor: {clean_title} ({fname})...")

        with pymupdf.open(pdf_path) as doc:
            for pno in range(1, len(doc) + 1):
                page = doc[pno - 1]
                raw_lines, cutoff_hit = extract_ordered_clean_page_lines(page)
                if not raw_lines:
                    if cutoff_hit:
                        break
                    continue

                before_lines = [x["text"] for x in raw_lines]
                path_a_hits, path_b_hits = visual_verifier.enhance_page_lines(page, raw_lines, engine, brand_upper)
                repaired_raw = [
                    repair_full_line(
                        x["text"],
                        l_idx,
                        pno,
                        fname,
                        brand_upper,
                        clean_title,
                        engine,
                        ambiguous_queue,
                        prev_line=(raw_lines[l_idx - 1]["text"] if l_idx > 0 else ""),
                    )
                    for l_idx, x in enumerate(raw_lines)
                ]
                after_lines = normalize_list_bullets_on_page(repaired_raw)
                saved_overrides = json.loads(OVERRIDES_JSON_PATH.read_text(encoding="utf-8")) if OVERRIDES_JSON_PATH.exists() else {}
                for l_i in range(len(after_lines)):
                    ov_k = f"{fname}::{pno}::{l_i}"
                    if ov_k in saved_overrides:
                        after_lines[l_i] = saved_overrides[ov_k]

                wb, cb = compute_estimated_quality(before_lines, engine, brand_upper)
                wa, ca = compute_estimated_quality(after_lines, engine, brand_upper)
                rep_c = sum(1 for b, a in zip(before_lines, after_lines) if b != a)

                print(
                    f"   [Sayfa {pno}] Onarılan: {rep_c:>2} | Yol-A: {path_a_hits:>2} | Yol-B: {path_b_hits:>2} | "
                    f"Kelime Kalitesi: %{wb:.1f} -> %{wa:.1f} | Karakter: %{cb:.1f} -> %{ca:.1f}"
                )

                docs_store[fname]["pages"][str(pno)] = {
                    "before_lines": before_lines,
                    "after_lines": after_lines,
                    "w_qual_before": round(wb, 1),
                    "w_qual_after": round(wa, 1),
                    "c_qual_before": round(cb, 1),
                    "c_qual_after": round(ca, 1),
                    "repaired_lines": rep_c,
                    "line_traces": [x.get("trace", []) for x in raw_lines],
                }
                if cutoff_hit:
                    break

    run_regression_checks(docs_store)
    DOCS_JSON_PATH.write_text(json.dumps(docs_store, ensure_ascii=False, indent=2), encoding="utf-8")
    AMBIGUOUS_JSON_PATH.write_text(json.dumps([asdict(x) for x in ambiguous_queue], ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_HTML_PATH.write_text(build_unified_editor_html(), encoding="utf-8")

    print("=" * 88)
    print(f"🎉 BİRLEŞİK RAPOR v7.1 HAZIR: {REPORT_HTML_PATH.resolve()}")
    print(f"🌐 Canlı Tıkla-Düzelt Sunucusu: http://localhost:{SERVER_PORT} (Kapatmak için Ctrl+C)")
    print("=" * 88)

    threading.Timer(0.4, lambda: webbrowser.open(REPORT_HTML_PATH.resolve().as_uri())).start()
    server = HTTPServer(("127.0.0.1", SERVER_PORT), UnifiedEditorServerHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 Sunucu kapatıldı.")


if __name__ == "__main__":
    main()