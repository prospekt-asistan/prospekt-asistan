"""Altın soru setini daha büyük bir korpusa uyarlar: eşdeğer ilaç listelerini karar CSV'sinden yeniler.

  python scripts/update_gold_set.py --clean-json data/prospekt_clean_v2_bench.json

- Soru metinleri değişmez; equivalent_drug_ids ve meta.kardes_var güncellenir. Hedef ilaç / kanıt yalnızca aşağıdaki
  DUZELTME tablosundaki sorularda değişir.
- Karar CSV'si (noktalı virgülle ayrılmış): karar = 1 (eşdeğer) / 0 (değil). Değiştirip betiği yeniden çalıştır.
- Her onaylı ilaç korpusla denetlenir: ilaç yoksa ya da kanıt cümlesi hiçbir chunk'ında geçmiyorsa hata verir.
- Cevapsız sorularda absent_terms korunur; terim korpusta varsa run_benchmark.py soruyu kendisi eler.
"""
from __future__ import annotations

import argparse, csv, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embbench.chunking import chunk_drugs
from embbench.data import load_drugs
from embbench.queries import load_queries, relevant_sets, save_queries

# Eski anahtarda yanlış belgeye bağlı sorular. q031 "GYNOMAX L"yi soruyor; eski hedef 5c1dedeb26289 metadata'da
# "GYNOMAX L" görünse de belgesi L'siz GYNOMAX'a ait (lidokain yok). Doğru belge b4b49b9c64997.
DUZELTME = {
    "q031": {"drug_id": "b4b49b9c64997",
             "evidence": "etkin madde olarak 100 mg tiokonazol, 150 mg tinidazol ve 100 mg lidokain"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-json", required=True)
    ap.add_argument("--src", default="results/queries_gold.jsonl")
    ap.add_argument("--kararlar", default="results/gold_v2_bench_kararlar.csv")
    ap.add_argument("--out", default="results/queries_gold_v2_bench.jsonl")
    a = ap.parse_args()
    if Path(a.src).resolve() == Path(a.out).resolve():
        sys.exit("--src ve --out aynı olamaz (eski altın set korunur)")

    approved = defaultdict(set)
    for r in csv.DictReader(open(a.kararlar, encoding="utf-8-sig", newline=""), delimiter=";"):
        if r["karar"].strip() not in ("0", "1"):
            sys.exit(f"{r['qid']} / {r['aday_drug_id']}: karar 0 ya da 1 olmalı, '{r['karar']}' yazılmış")
        if r["karar"].strip() == "1":
            approved[r["qid"]].add(r["aday_drug_id"])

    drugs = {d.drug_id: d for d in load_drugs(a.clean_json)}
    qs = load_queries(a.src)
    errors = [f"{q}: soru setinde yok ya da cevapsız" for q in set(approved) - {q.qid for q in qs if q.answerable}]
    for q in qs:
        for alan, deger in DUZELTME.get(q.qid, {}).items():
            setattr(q, alan, deger)
        if q.drug_id and q.drug_id not in drugs:
            errors.append(f"{q.qid}: hedef ilaç korpusta yok ({q.drug_id})")
            continue
        if not q.answerable:
            continue
        q.equivalent_drug_ids = sorted(approved[q.qid] - {q.drug_id})
        q.meta["kardes_var"] = bool(q.equivalent_drug_ids)
        by_drug = {i: chunk_drugs([drugs[i]]) for i in (q.drug_id, *q.equivalent_drug_ids) if i in drugs}
        rel = relevant_sets(q, by_drug)
        if not rel["strict"]:
            errors.append(f"{q.qid}: kanıt cümlesi hedef ilaçta bulunamadı")
        for i in q.equivalent_drug_ids:
            if not {c.chunk_id for c in by_drug.get(i, [])} & rel["lenient"]:
                errors.append(f"{q.qid}: eşdeğer {i} korpusta yok ya da kanıtı içermiyor")
    if errors:
        sys.exit("HATA, dosya yazılmadı:\n  " + "\n  ".join(errors))
    save_queries(qs, a.out)
    ans = [q for q in qs if q.answerable]
    print(f"{len(qs)} soru -> {a.out} (cevaplanabilir {len(ans)}, cevapsız {len(qs) - len(ans)}, "
          f"eşdeğerli {sum(bool(q.equivalent_drug_ids) for q in ans)}, "
          f"toplam eşdeğer {sum(len(q.equivalent_drug_ids) for q in ans)})")


if __name__ == "__main__":
    main()
