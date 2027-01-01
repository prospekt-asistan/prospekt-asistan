"""Arkadaşın soru_seti.jsonl dosyasını benchmark formatına (Tier 1 / ALTIN) çevirir.

  python scripts/import_gold_set.py --src soru_seti.jsonl --out results/queries_gold.jsonl

- kanit -> evidence (chunk ID'lerine DEĞİL kanıt cümlesine bağlanır; chunking değişse de geçerli kalır)
- alt_kanit (opsiyonel, str ya da liste) -> alt_evidence: aynı soruyu cevaplayan başka cümleler, biri yeter
- esdeger_chunk_idleri -> equivalent_drug_ids (esnek metrik: aynı bilgi, kardeş ilaç)
- tip alanı iki ekseni karıştırıyordu; burada ayrılır:
    meta.dil        : kolay | parafraz        (soru dili)
    meta.kardes_var : esdeğer ilaç var mı     (otomatik)
    meta.doz_ozgu   : cevap doza özgü mü      (tip == doz_varyant)
    meta.tip        : orijinal etiket (korunur)
- cevapsız sorular: answerable=False. İlaç adı geçmeyen/korpusa bağlı olanlara absent_terms eklenir; bu
  terimlerden biri korpusta bulunursa soru otomatik elenir (örn. tam veride 'Parol' vardır).
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embbench.data import SECTION_ORDER
from embbench.queries import Query, save_queries

# Korpusa bağlı cevapsızlar: bu ürünler/etken maddeler korpusta VARSA soru cevaplanabilir hale gelir.
ABSENT_TERMS = {
    "q059": ["PAROL"],
    "q064": ["OZEMPIC", "SEMAGLUTID"],
    "q066": ["PARASETAMOL", "PARACETAMOL", "IBUPROFEN"],
}
# Kanıt cümlesinde OCR kalıntısı görülen sorular (elle işaretlendi; OCR düzeltilince güncelle).
OCR_SUSPECT = {"q022", "q028", "q052"}


def section_key(bolum):
    return SECTION_ORDER[int(bolum[0])] if bolum and bolum[0].isdigit() else None


def drug_of(chunk_id):
    return chunk_id.rsplit("_KT_", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="results/queries_gold.jsonl")
    a = ap.parse_args()
    qs = []
    for l in open(a.src, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        eq = sorted({drug_of(c) for c in r["esdeger_chunk_idleri"]} - {r["drug_id"]})
        tip = r["tip"]
        qs.append(Query(
            qid=r["id"], text=r["soru"], tier=1, drug_id=r["drug_id"], section=section_key(r["bolum"]),
            evidence=r["kanit"], answerable=r["cevaplanabilir"],
            alt_evidence=([r["alt_kanit"]] if isinstance(r.get("alt_kanit"), str) else list(r.get("alt_kanit") or [])), equivalent_drug_ids=eq,
            absent_terms=ABSENT_TERMS.get(r["id"], []),
            meta={"tip": tip, "dil": tip if tip in ("kolay", "parafraz") else "",
                  "kardes_var": bool(eq), "doz_ozgu": tip == "doz_varyant",
                  "ocr_suspect": r["id"] in OCR_SUSPECT, "ilac_adi": r["ilac_adi"]}))
    save_queries(qs, a.out)
    ans = [q for q in qs if q.answerable]
    print(f"{len(qs)} soru -> {a.out} (cevaplanabilir {len(ans)}, cevapsız {len(qs)-len(ans)}, "
          f"eşdeğerli {sum(bool(q.equivalent_drug_ids) for q in ans)})")


if __name__ == "__main__":
    main()
