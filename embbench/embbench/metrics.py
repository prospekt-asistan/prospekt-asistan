"""Retrieval + 'temizlik' metrikleri.

KATI (strict): yalnızca sorulan ilacın doğru chunk'ı sayılır.
ESNEK (_len) : aynı bilgiyi içeren eşdeğer (kardeş) ilaç chunk'ları da doğru sayılır.
  Birden çok doğru chunk genelde AYNI cümlenin geçtiği alternatif yerlerdir (bölüm 2 ve 3 gibi):
  bu yüzden hit@k / MRR / nDCG birincil metriktir, recall@k ikincildir.

Temizlik (sağlık için kritik):
  wrong_drug_top1       top-1 chunk sorulan ilaçtan değil (kardeş ilaç dahil)
  unrelated_drug_top1   top-1 chunk ne sorulan ne de EŞDEĞER (aynı cümleyi içeren) ilaçtan
  unrelated_ingredient_top1  top-1 chunk başka ETKEN MADDEDEN (arkadaşın 'ilgisiz ilaç@1' tanımı)
  dose_sibling_top1     doza özgü soruda top-1 aynı etken maddeli başka doz (yalnız doz_ozgu sorular)
  wrong_drug@k          top-k içinde sorulan ilaçtan olmayan chunk oranı
  same_element_wrong@5  yanlış ilaçlardan kaçı aynı etken maddeli (jenerik karışıklığı)
  wrong_section_top1    top-1 doğru ilaç ama yanlış bölüm (yalnız Tier 0)
  noise_chars@5         top-5 karakterlerinin kaçı ilgisiz chunk'ta (Tier 1'de anlamlı)
  dup@5                 top-5 içinde birebir aynı metin
Çoklu ilaç (Tier 2):
  cover_all@k           tüm hedef ilaçların bölümü top-k içinde (A ve B)
  cover_any@k           en az birinin bölümü top-k içinde
  outside_targets@5     top-5'in hedef ilaçlar dışından gelen oranı
"""
from __future__ import annotations

import math

import numpy as np

from .chunking import Chunk
from .queries import Query, fold

KS = (1, 3, 5, 10)


def _rank_block(flags: list[bool], n_rel: int, suffix: str = "", full: bool = True) -> dict:
    out: dict = {}
    for k in KS:
        if not full and k not in (1, 5):
            continue
        hits = sum(flags[:k])
        out[f"hit@{k}{suffix}"] = float(hits > 0)
        if full:
            out[f"recall@{k}{suffix}"] = hits / n_rel if n_rel else float("nan")
            out[f"precision@{k}{suffix}"] = hits / k
    out[f"mrr@10{suffix}"] = next((1.0 / (i + 1) for i, f in enumerate(flags[:10]) if f), 0.0)
    dcg = sum(f / math.log2(i + 2) for i, f in enumerate(flags[:10]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n_rel, 10)))
    out[f"ndcg@10{suffix}"] = dcg / ideal if ideal else float("nan")
    return out


def per_query_metrics(q: Query, ranked: list[Chunk], rel: dict, elem_of: dict | None = None) -> dict:
    if "targets" in rel:  # çoklu ilaç
        tsets = rel["targets"]
        out: dict = {}
        for k in (1, 3, 5, 10):
            covered = [any(c.chunk_id in s for c in ranked[:k]) for s in tsets]
            out[f"cover_all@{k}"] = float(all(covered))
            out[f"cover_any@{k}"] = float(any(covered))
        tdrugs = {t["drug_id"] for t in q.targets}
        out["outside_targets@5"] = sum(c.drug_id not in tdrugs for c in ranked[:5]) / 5
        return out

    strict, lenient = rel["strict"], rel["lenient"]
    out = {"n_relevant": len(strict)}
    out.update(_rank_block([c.chunk_id in strict for c in ranked], len(strict)))
    if lenient != strict:
        out.update(_rank_block([c.chunk_id in lenient for c in ranked], len(lenient), "_len", full=False))
    else:  # eşdeğer yoksa esnek = katı (ortalamalarda tutarlılık için)
        out.update(_rank_block([c.chunk_id in strict for c in ranked], len(strict), "_len", full=False))

    ok_drugs = {q.drug_id, *q.equivalent_drug_ids}
    for k in (1, 5):
        out[f"wrong_drug@{k}"] = sum(c.drug_id != q.drug_id for c in ranked[:k]) / k
    out["wrong_drug_top1"] = float(ranked[0].drug_id != q.drug_id)
    out["unrelated_drug_top1"] = float(ranked[0].drug_id not in ok_drugs)
    if elem_of and q.drug_id in elem_of:  # arkadaşın tanımı: kardeş = aynı etken madde (Türkçe harfler katlanır)
        t_el, top = fold(elem_of[q.drug_id]), ranked[0]
        wrong1 = top.drug_id != q.drug_id
        same_el = fold(top.element) == t_el
        out["unrelated_ingredient_top1"] = float(wrong1 and not same_el)  # başka etken madde: asıl tehlikeli hata
        if q.meta.get("doz_ozgu"):  # doza özgü soruda 1. sırada kardeş (başka doz) ürün
            out["dose_sibling_top1"] = float(wrong1 and same_el)
    wrong5 = [c for c in ranked[:5] if c.drug_id != q.drug_id]
    target_el = next((c.element for c in ranked if c.drug_id == q.drug_id), None)
    out["same_element_wrong@5"] = (
        sum(c.element == target_el for c in wrong5) / len(wrong5) if wrong5 and target_el else float("nan"))
    if q.tier == 0 and q.section:
        out["wrong_section_top1"] = float(ranked[0].drug_id == q.drug_id and ranked[0].section != q.section)
    top5 = ranked[:5]
    flags5 = [c.chunk_id in lenient for c in top5]
    tot = sum(len(c.text) for c in top5) or 1
    out["noise_chars@5"] = sum(len(c.text) for c, f in zip(top5, flags5) if not f) / tot
    texts = [c.text for c in top5]
    out["dup@5"] = 1 - len(set(texts)) / len(texts)
    return out


def aggregate(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k, v in r.items() if k != "n_relevant" and isinstance(v, float)})
    out = {}
    for k in keys:
        vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
        out[k] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
    return out


def abstention_stats(ans_scores: list[float], unans_scores: list[float]) -> dict:
    """'Bulamadım' diyebilme için benzerlik skoru tek başına yeter mi?
    AUROC: cevaplanabilir sorular cevapsızlardan daha yüksek top-1 skor alıyor mu (0.5 = rastgele).
    reject@ans90: cevaplanabilirlerin %90'ını kabul eden eşikte cevapsızların kaçı reddedilir."""
    if len(ans_scores) < 3 or len(unans_scores) < 1:
        return {"abst_auroc": float("nan"), "abst_reject@ans90": float("nan")}
    a, u = np.array(ans_scores), np.array(unans_scores)
    auroc = float(np.mean([(x > y) + 0.5 * (x == y) for x in a for y in u]))
    thr = np.percentile(a, 10)
    return {"abst_auroc": auroc, "abst_reject@ans90": float(np.mean(u < thr))}
