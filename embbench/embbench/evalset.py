"""Hibrit (LLM + manuel onay) soru seti: örnekleme, şema, otomatik kalite kontrol, embbench biçimine çevirme.

Asıl anahtar KANIT CÜMLESİDİR (reference_answer + doc_id). ground_truth_chunk_id ondan hesaplanır; chunk boyutu
değişince `resolve_chunks` ile yeniden bulunur. Komut satırı: scripts/build_eval_set.py. Açıklama: EVAL_SET.md.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter, defaultdict

from rapidfuzz import fuzz

from .chunking import SECTION_LABELS, Chunk
from .data import Drug
from .queries import Query, _short_name, fold

CATEGORIES = ("factual", "colloquial", "constraint", "disambiguation", "negative")
DIFFICULTIES = ("easy", "medium", "hard")
STATUSES = ("auto_generated", "human_reviewed", "approved")
S1, S2, S3, S4, S5 = [k for k in SECTION_LABELS if k != "header"]
# Kategori -> soru çıkarılacak bölümler. Liste sırayla dolaşılır, böylece uzun bölümler örneklemi ele geçirmez.
SECTIONS = {
    "factual": [S1, S3, S5, "header"],
    "colloquial": [S4, S2, S1],
    "constraint": [S2, S3],
    "disambiguation": [S3, S1, "header"],
    "negative": [None],
}
FORMS = ["ağızda dağılan tablet", "çiğneme tableti", "efervesan tablet", "film kaplı tablet", "film tablet", "tablet",
         "kapsül", "şurup", "süspansiyon", "göz damlası", "damla", "krem", "merhem", "pomad", "jel", "losyon",
         "sprey", "ovül", "supozituvar", "draje", "granül", "saşe", "flakon", "ampul", "enjektör", "infüzyon", "çözelti"]
_CONSTRAINT = re.compile(r"hamile|gebe|emzir|bobrek|karaciger|yasin alt|yas alt|cocuk|yasli|birlikte kullan|etkiles")
_BROKEN = re.compile("[\ufffd\ue000-\uf8ff]")
_NEG = re.compile(r"\b\w*(?:mayiniz|meyiniz|mamali\w*|memeli\w*|mamak\w*|memek\w*|maz|mez|mamis\w*|memis\w*)\b|\bdegil\w*|\byok\w*")
# PDF'ten kalan sayfa numarası ve e-imza satırları: içerik değildir, ürünler arasında fark sayılmaz
BOILERPLATE = re.compile(r"^\s*(?:sayfa\s*)?\d+\s*(?:[|/]\s*\d+)?\s*$|elektronik imza|belge do[gğ]rulama|belge takip|turkiye\.gov\.tr",
                         re.IGNORECASE)
_SALT = {"hidroklorur", "sodyum", "potasyum", "kalsiyum", "maleat", "tartarat", "sulfat", "fosfat", "fumarat",
         "dihidroklorur", "hemifumarat", "trometamin", "monohidrat", "bakiniz", "icerigine", "icerige"}
_STOP = {"icin", "kadar", "hangi", "nasil", "nedir", "neden", "bana", "benim", "ilac", "ilaci", "ilacin", "olur",
         "olabilir", "kullan", "kullanabilir", "miyim", "miyiz", "gunde", "daha", "veya", "gibi", "sonra", "once"}


def toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(s or ""))


def variant_toks(s: str) -> set[str]:
    """Ürünü ayıran kelimeler; '2G' ile '2 g', '0,5' ile '0.5' aynı sayılır."""
    s = re.sub(r"(\d)[.,](\d)", r"\1x\2", fold(s or ""))
    return set(re.findall(r"\d+(?:x\d+)?|[a-z]+", s))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def nums(s: str) -> Counter:
    return Counter(n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", s or ""))


def form_of(name: str) -> str | None:
    f = fold(name)
    return next((x for x in FORMS if fold(x) in f), None)


def ingredient_key(d: Drug) -> frozenset:
    """Tuz adları ve yazım farkları atılmış etken madde kümesi; boşsa (ör. 'KÜB'E BAKINIZ') karşılaştırılmaz."""
    return frozenset(t[:7] for t in toks(d.element) if len(t) >= 5 and t not in _SALT)


def name_matches_document(d: Drug) -> bool:
    """Ürün adındaki marka kelimeleri belgenin başlığında geçiyor mu? (q031'deki yanlış belge hatasını önler.)
    Tek harfli ekler de ('L', 'P') aranır; onlar çoğu zaman ayrı bir ürünü gösterir."""
    head = set(toks(d.sections.get("header", "")[:300]))
    name = re.split(r"\s+%?\s*\d", d.drug_name, maxsplit=1)[0]
    form = {t for x in FORMS for t in toks(x)}
    words = [t for t in toks(name) if t not in form]
    return bool(words) and set(words) <= head


def word_window(text: str, lo: int, hi: int) -> str:
    """[lo:hi] aralığını kelime sınırlarına genişletir (rakamlar ortadan kesilmesin)."""
    while lo > 0 and not text[lo - 1].isspace():
        lo -= 1
    while hi < len(text) and not text[hi].isspace():
        hi += 1
    return text[lo:hi]


# ------------------------------------------------------------------ 1) katmanlı örnekleme
def allocate(n: int, weights: dict[str, float]) -> dict[str, int]:
    """n soruyu ağırlıklara göre tam sayıya böler (en büyük kalan yöntemi)."""
    tot = sum(weights.values())
    raw = {k: n * w / tot for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def siblings_of(drugs: list[Drug]) -> dict[str, list[Drug]]:
    """drug_id -> aynı markanın diğer ürünleri."""
    g = defaultdict(list)
    for d in drugs:
        g[fold(_short_name(d))].append(d)
    return {d.drug_id: [x for x in g[fold(_short_name(d))] if x.drug_id != d.drug_id] for d in drugs}


def sample_tasks(drugs: list[Drug], chunks: list[Chunk], sets: dict, seed: int = 42, exclude: set | None = None,
                 max_per_ingredient: int = 2, max_per_drug: int = 1) -> list[dict]:
    """sets: {"golden": {"n": 60, "weights": {...}}, "silver": {...}}. Kategoriler ve bölümler
    sırayla dolaşılır, böylece ilaçlar tükenirse eksik tek kategoriye yığılmaz. İlaç başına en çok max_per_drug soru
    (hep farklı kategoriden), etken madde başına en çok max_per_ingredient ilaç."""
    rng = random.Random(seed)
    names = Counter(fold(d.drug_name) for d in drugs)
    ok = {d.drug_id: d for d in drugs if d.drug_id not in (exclude or set()) and names[fold(d.drug_name)] == 1
          and ingredient_key(d) and name_matches_document(d)}
    sib = siblings_of(drugs)
    by_drug = defaultdict(list)
    for c in chunks:
        by_drug[c.drug_id].append(c)
    usable = [c for c in chunks if c.drug_id in ok and len(c.text) >= 300 and not _BROKEN.search(c.text)]
    rng.shuffle(usable)
    by_sec = defaultdict(list)
    for c in usable:
        by_sec[c.section].append(c)
    order = [d for d in ok.values() if not any(_BROKEN.search(t) for t in d.sections.values())]
    rng.shuffle(order)
    used, per_el, tasks = defaultdict(dict), Counter(), []  # used: ilaç -> {kategori: parça}

    def sibling_text(d: Drug, c: Chunk):
        """Neredeyse aynı cümleyi FARKLI rakamla yazan kardeş ürün (ör. 50 yerine 30 tablet) ve oradaki parça.
        Ürün adındaki doz rakamı fark sayılmaz; yoksa '50 mg içerir' gibi sorudan belli olan farklar seçilir."""
        lines = [mask(l, d) for l in c.text.split("\n") if re.search(r"\d", l) and len(l) >= 30 and not BOILERPLATE.search(l)]
        own = nums(d.drug_name)
        for s in sib[d.drug_id]:
            if fold(s.drug_name) == fold(d.drug_name):
                continue
            cand = [(x, norm(mask(x.text, s))) for x in by_drug[s.drug_id] if x.section == c.section]
            for l in lines:
                hits = [(m.score, x, nums(word_window(t, m.dest_start, m.dest_end))) for x, t in cand
                        if (m := fuzz.partial_ratio_alignment(l, t, score_cutoff=80))]
                if not hits:
                    continue
                _, x, n = max(hits, key=lambda h: h[0])
                mine, other = set(nums(l)) - set(own), set(n) - set(nums(s.drug_name))
                if mine and other and not mine & other:
                    return s, x
        return None

    def take(cat: str, sec: str | None):
        """Önce hiç sorulmamış ilaçlar; kalmadıysa başka kategoriden sorulmuş ilacın BAŞKA bir parçası."""
        return _take(cat, sec, True) or (_take(cat, sec, False) if max_per_drug > 1 else None)

    def _take(cat: str, sec: str | None, fresh: bool):
        pool = [(d, None) for d in order] if cat == "negative" else [(ok[c.drug_id], c) for c in by_sec[sec]]
        for d, c in pool:
            mine = used.get(d.drug_id, {})
            if fresh == bool(mine) or (c and c.chunk_id in mine.values()):
                continue
            if cat in mine or len(mine) >= max_per_drug or (not mine and per_el[ingredient_key(d)] >= max_per_ingredient):
                continue
            extra = None
            if cat == "constraint" and not _CONSTRAINT.search(fold(c.text)):
                continue
            if cat == "disambiguation":
                extra = sibling_text(d, c)
                if extra is None:
                    continue
            per_el[ingredient_key(d)] += not mine
            used[d.drug_id][cat] = c.chunk_id if c else None
            return d, c, extra
        return None

    for set_name, cfg in sets.items():  # altın önce gelir: zor vakalarda ilk seçim onundur
        left = allocate(cfg["n"], cfg["weights"])
        turn, start = Counter(), len(tasks)
        while any(left.values()):
            progressed = False
            for cat in left:
                if not left[cat]:
                    continue
                secs = SECTIONS[cat]
                got = None
                for _ in secs:  # sıradaki bölümde uygun parça yoksa sonrakine geç
                    sec = secs[turn[cat] % len(secs)]
                    turn[cat] += 1
                    if got := take(cat, sec):
                        break
                if got is None:
                    continue
                progressed, left[cat] = True, left[cat] - 1
                d, c, extra = got
                h = hashlib.md5(f"{d.drug_id}|{c.chunk_id if c else 'doc'}|{cat}".encode()).hexdigest()[:6]
                tasks.append({
                    "task_id": f"{set_name[0].upper()}-{cat[:3].upper()}-{h}", "set": set_name, "category": cat,
                    "drug_id": d.drug_id, "drug_name": d.drug_name, "brand": _short_name(d),
                    "active_ingredient": d.element, "target_form": form_of(d.drug_name),
                    "section": c.section if c else None, "chunk_id": c.chunk_id if c else None,
                    "needs_variant": bool(sib[d.drug_id]),
                    "text": c.text if c else "\n\n".join(t for t in d.sections.values() if t),
                    "sibling": {"drug_id": extra[0].drug_id, "drug_name": extra[0].drug_name, "text": extra[1].text}
                    if extra else None})
            if not progressed:
                print(f"UYARI: {set_name}: uygun parça kalmadı, eksik: {({k: v for k, v in left.items() if v})}")
                break
        tasks[start:] = sorted(tasks[start:], key=lambda t: CATEGORIES.index(t["category"]))
    return tasks


def task_prompt(t: dict) -> str:
    """Tek görev için kullanıcı mesajı (sistem promptu: prompts/reverse_qa_system.md)."""
    head = [f"task_id: {t['task_id']}", f"kategori: {t['category']}", f"ilac: {t['drug_name']}", f"marka: {t['brand']}",
            f"etken_madde: {t['active_ingredient']}", f"form: {t['target_form'] or '-'}",
            f"bolum: {SECTION_LABELS.get(t['section'], 'belgenin tamamı')}",
            f"ayirt_edici_gerekli: {'evet' if t['needs_variant'] else 'hayir'}"]
    tag = "belge" if t["category"] == "negative" else "metin"
    body = f"<{tag}>\n{t['text']}\n</{tag}>"
    if t["sibling"]:
        body += f"\n<kardes_metin ilac=\"{t['sibling']['drug_name']}\">\n{t['sibling']['text']}\n</kardes_metin>"
    return "\n".join(head) + "\n" + body


# ------------------------------------------------------------------ 2) kayıt şeması
def make_record(t: dict, r: dict, generator: str) -> dict:
    neg = t["category"] == "negative"
    return {
        "query_id": t["task_id"], "set": t["set"], "question": norm(r.get("question")), "category": t["category"],
        "difficulty": r.get("difficulty"), "drug_name": t["drug_name"], "target_form": t["target_form"],
        "doc_id": t["drug_id"], "section_key": t["section"], "section_title": SECTION_LABELS.get(t["section"]),
        "reference_answer": "" if neg else norm(r.get("reference_answer")), "is_unanswerable": neg,
        "ground_truth_chunk_id": None, "all_ground_truth_chunk_ids": [], "equivalent_doc_ids": [],
        "absent_terms": [norm(x) for x in r.get("absent_terms") or []] if neg else [],
        "validation_status": "auto_generated", "reviewer_notes": "",
        "generator": generator, "generator_note": norm(r.get("note")),
        "qc": {"errors": [], "warnings": [], "lexical_overlap": None}}


# ------------------------------------------------------------------ 3) otomatik kalite kontrol
def mask(text: str, d: Drug) -> str:
    """İlaç adını maskeler: farklı markaların aynı cümlesi aynı görünsün."""
    out = fold(text)
    for w in sorted({t for t in toks(_short_name(d)) if len(t) >= 3}, key=len, reverse=True):
        out = re.sub(rf"\b{w}\b", "xilac", out)
    return out


def lexical_overlap(question: str, evidence: str, d: Drug) -> float:
    """Sorudaki anlamlı kelimelerin kaçta kaçı (ilk 5 harf) kanıtta geçiyor? 0 = tamamen farklı kelimeler."""
    brand = set(toks(_short_name(d)))
    q = {t[:5] for t in toks(question) if len(t) >= 4 and t not in _STOP and t not in brand}
    e = {t[:5] for t in toks(evidence)}
    return round(len(q & e) / len(q), 2) if q else 0.0


def longest_copied_words(question: str, text: str) -> int:
    """Soruda metinden aynen alınmış en uzun ardışık kelime dizisi."""
    q, hay = toks(question), " " + " ".join(toks(text)) + " "
    best = 0
    for i in range(len(q)):
        while i + best < len(q) and " " + " ".join(q[i:i + best + 1]) + " " in hay:
            best += 1
    return best


class Checker:
    """Tüm korpusu bir kez indeksler; `check` tek kaydı denetler, `check_duplicates` seti denetler."""

    def __init__(self, drugs: list[Drug], chunks: list[Chunk]):
        self.drugs = {d.drug_id: d for d in drugs}
        self.by_drug = defaultdict(list)
        for c in chunks:
            self.by_drug[c.drug_id].append(c)
        self.siblings = siblings_of(drugs)
        self.by_ing = defaultdict(list)
        for d in drugs:
            if ingredient_key(d):
                self.by_ing[ingredient_key(d)].append(d)

    def resolve_chunks(self, rec: dict) -> list[str]:
        """Kanıtı birebir içeren chunk'lar. Chunking değişince yeniden çağrılması yeterlidir."""
        ev = norm(rec["reference_answer"])
        return [c.chunk_id for c in self.by_drug[rec["doc_id"]] if ev and ev in norm(c.text)]

    def same_information(self, ev: str, d: Drug, other: Drug, threshold: float = 90.0) -> bool:
        """other'da aynı bilgi var mı: ilaç adı dışında neredeyse aynı cümle, AYNI rakamlar, aynı olumsuzluk."""
        a = mask(ev, d)
        for c in self.by_drug[other.drug_id]:
            b = mask(c.text, other)
            if len(a) < 25:
                if a in b:
                    return True
                continue
            m = fuzz.partial_ratio_alignment(a, b, score_cutoff=threshold)
            if not m:
                continue
            w = word_window(b, m.dest_start, m.dest_end)
            if nums(w) == nums(a) and len(_NEG.findall(w)) == len(_NEG.findall(a)):
                return True
        return False

    def find_equivalents(self, rec: dict) -> list[str]:
        d = self.drugs[rec["doc_id"]]
        if rec["is_unanswerable"] or rec["category"] == "disambiguation":
            return []  # ayırt etme sorusunda kardeş ürün tanım gereği yanlıştır
        return sorted(x.drug_id for x in self.by_ing.get(ingredient_key(d), []) if x.drug_id != d.drug_id
                      and self.same_information(rec["reference_answer"], d, x))

    def check(self, rec: dict) -> dict:
        """rec'i yerinde günceller: qc, ground_truth_chunk_id, equivalent_doc_ids."""
        err, warn = [], []
        d = self.drugs[rec["doc_id"]]
        q, ev = rec["question"], rec["reference_answer"]
        doc = "\n".join(t for t in d.sections.values() if t)
        qt, brand = toks(q), toks(_short_name(d))
        if not q:
            err.append("soru boş")
        if "".join(brand) not in "".join(qt):  # 'KETINEL'i' -> ketinel + i; bitişik/tireli yazımı da yakalar
            err.append("ilaç adı soruda geçmiyor")
        if rec["difficulty"] not in DIFFICULTIES:
            err.append(f"zorluk geçersiz: {rec['difficulty']}")
        if not 15 <= len(q) <= 250:
            warn.append(f"soru uzunluğu {len(q)} karakter")
        if re.search(r"\b(yukaridaki|bu metin|metinde|metne gore|prospektuse gore|belgede)\b", fold(q)):
            err.append("soru metne atıf yapıyor")
        rec["equivalent_doc_ids"], overlap = [], None

        if rec["is_unanswerable"]:
            if ev:
                err.append("tuzak soruda kanıt olmamalı")
            if not rec["absent_terms"]:
                err.append("absent_terms boş, tuzak denetlenemiyor")
            found = [t for t in rec["absent_terms"] if fold(t) in fold(doc)]
            if found:
                err.append(f"belgede geçiyor: {', '.join(found)}")
            if any(len(fold(t)) < 3 for t in rec["absent_terms"]):
                err.append("absent_terms çok kısa")
            if rec["absent_terms"] and not any(fold(t)[:5] in fold(q) for t in rec["absent_terms"]):
                warn.append("absent_terms soruda geçmiyor")
            rec["ground_truth_chunk_id"], rec["all_ground_truth_chunk_ids"] = None, []
        else:
            ids = self.resolve_chunks(rec)
            keep = rec["ground_truth_chunk_id"] if rec["ground_truth_chunk_id"] in ids else (ids[0] if ids else None)
            rec["ground_truth_chunk_id"], rec["all_ground_truth_chunk_ids"] = keep, ids
            if not ids:
                err.append("kanıt metinde birebir yok")
            if len(ev) < 12:
                err.append("kanıt çok kısa")
            elif len(ev) < 30:
                warn.append("kanıt kısa, başka yerlerle karışabilir")
            if len(ev) > 400:
                warn.append("kanıt çok uzun")
            if len(ids) > 3:
                warn.append(f"kanıt {len(ids)} ayrı parçada geçiyor (genel cümle olabilir)")
            overlap = lexical_overlap(q, ev, d)
            n_copy = longest_copied_words(q, ev)
            if n_copy >= 6:
                err.append(f"soru kanıttan {n_copy} kelime kopyalıyor")
            elif n_copy >= 4:
                warn.append(f"soru kanıttan {n_copy} kelime kopyalıyor")
            if rec["category"] == "colloquial" and overlap >= 0.5:
                warn.append(f"hasta dili zayıf (kelime ortaklığı {overlap})")
            if ids:
                rec["equivalent_doc_ids"] = self.find_equivalents(rec)
                amb = self._ambiguous(rec, d, variant_toks(q))
                if amb:
                    msg = f"hangi ürün belli değil: {', '.join(amb[:3])}"
                    (err if rec["category"] == "disambiguation" else warn).append(msg)
        rec["qc"] = {"errors": err, "warnings": warn, "lexical_overlap": overlap}
        return rec

    def _ambiguous(self, rec: dict, d: Drug, q_tokens: set) -> list[str]:
        """Aynı markanın, cevabı farklı olan ve sorudan ayırt edilemeyen ürünleri."""
        out = []
        for s in self.siblings[d.drug_id]:
            if s.drug_id in rec["equivalent_doc_ids"]:
                continue
            if rec["category"] != "disambiguation" and self.same_information(rec["reference_answer"], d, s):
                continue
            distinct = variant_toks(d.drug_name) - variant_toks(s.drug_name) - {"mg", "ml", "g", "mcg", "iu"}
            if not any(t in q_tokens or (len(t) >= 4 and any(x.startswith(t) for x in q_tokens)) for t in distinct):
                out.append(s.drug_name)
        return out

    def check_duplicates(self, recs: list[dict], existing: list[str] = (), same_pattern_limit: int = 3) -> None:
        """Tekrar eden sorular. existing: eski altın setin soru metinleri."""
        seen = {" ".join(toks(x)): "eski set" for x in existing}
        patterns, by_doc = Counter(), defaultdict(list)
        for r in recs:
            key = " ".join(toks(r["question"]))
            if not key:
                continue
            if key in seen:
                r["qc"]["errors"].append(f"aynı soru var: {seen[key]}")
            seen.setdefault(key, r["query_id"])
            for other in by_doc[r["doc_id"]]:
                if fuzz.token_sort_ratio(key, " ".join(toks(other["question"]))) >= 85:
                    r["qc"]["errors"].append(f"aynı ilaçta çok benzer soru: {other['query_id']}")
            by_doc[r["doc_id"]].append(r)
            p = mask(r["question"], self.drugs[r["doc_id"]])
            patterns[p] += 1
            if patterns[p] > same_pattern_limit:
                r["qc"]["warnings"].append("aynı soru kalıbı çok tekrarlanmış")


# ------------------------------------------------------------------ 4) embbench biçimine çevirme
def to_query(rec: dict) -> Query:
    """golden -> Tier 1, silver -> Tier 3. Eski soru dosyalarıyla aynı şema; run_benchmark.py doğrudan okur."""
    return Query(
        qid=rec["query_id"], text=rec["question"], tier=1 if rec["set"] == "golden" else 3, drug_id=rec["doc_id"],
        section=rec["section_key"], evidence=rec["reference_answer"] or None, answerable=not rec["is_unanswerable"],
        equivalent_drug_ids=rec["equivalent_doc_ids"],
        meta={"tip": rec["category"], "difficulty": rec["difficulty"], "kardes_var": bool(rec["equivalent_doc_ids"]),
              "doz_ozgu": rec["category"] == "disambiguation", "ilac_adi": rec["drug_name"],
              "validation_status": rec["validation_status"]})
