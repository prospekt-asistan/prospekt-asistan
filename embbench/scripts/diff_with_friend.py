"""İki aracın soru bazlı sonuçlarını karşılaştırır (arkadaşın bizim_sonuclar_*.json biçimi).

  python scripts/diff_with_friend.py --ours results/parity/soru_bazli_bge-m3_dense_B_embed_text.json \
                                     --theirs data/embbench_icin/bizim_sonuclar_bge_m3_filtresiz.json

Çıktı: iki taraf için özet metrikler, ilk-10 örtüşmesi, sırası ya da 1. skoru ayrışan sorular.
Yorum: sıralar soru bazında birebir aynıysa araçlar eşdeğerdir; fark yalnızca birkaç soruda ve skorlar ~3-4. hanede
ayrışıyorsa (fp16/halfvec) kabul edilebilir. Sıra farkları varsa o soruların ilk-10 listesi yan yana basılır.
"""
import argparse
import json


def load(p):
    return {r["id"]: r for r in json.load(open(p, encoding="utf-8"))}


def summ(rows, key):
    a = [r for r in rows.values() if r["cevaplanabilir"]]
    n = len(a)
    ks = [r[key] for r in a]
    h = lambda k: sum(1 for x in ks if x and x <= k) / n
    return f"hit@1={h(1):.3f} hit@3={h(3):.3f} hit@5={h(5):.3f} hit@10={h(10):.3f} MRR={sum(1/x for x in ks if x)/n:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--score-tol", type=float, default=0.005, help="1. skor farkı bunun altındaysa aynı sayılır")
    a = ap.parse_args()
    O, T = load(a.ours), load(a.theirs)
    common = sorted(set(O) & set(T))
    print(f"ortak soru: {len(common)} (bizde {len(O)}, onlarda {len(T)})")
    print("\nbiz    katı  :", summ({k: O[k] for k in common}, "sira_kati"))
    print("onlar  katı  :", summ({k: T[k] for k in common}, "sira_kati"))
    print("biz    esnek :", summ({k: O[k] for k in common}, "sira_esnek"))
    print("onlar  esnek :", summ({k: T[k] for k in common}, "sira_esnek"))
    same_top1 = [k for k in common if O[k]["ilk10"][0] == T[k]["ilk10"][0]]
    same_top10 = [k for k in common if O[k]["ilk10"] == T[k]["ilk10"]]
    same_set10 = [k for k in common if set(O[k]["ilk10"]) == set(T[k]["ilk10"])]
    print(f"\n1. sonuç aynı: {len(same_top1)}/{len(common)} | ilk-10 sırasıyla aynı: {len(same_top10)}/{len(common)} "
          f"| ilk-10 küme olarak aynı: {len(same_set10)}/{len(common)}")
    sc = [abs(O[k]["ilk_skor"] - T[k]["ilk_skor"]) for k in common]
    print(f"1. skor farkı: ortalama {sum(sc)/len(sc):.4f}, en büyük {max(sc):.4f}")
    diff = [k for k in common if O[k]["sira_kati"] != T[k]["sira_kati"] or O[k]["sira_esnek"] != T[k]["sira_esnek"]]
    print(f"\nsırası ayrışan soru: {len(diff)}")
    for k in diff:
        print(f"  {k} [{T[k]['tip']}] katı biz={O[k]['sira_kati']} onlar={T[k]['sira_kati']} | "
              f"esnek biz={O[k]['sira_esnek']} onlar={T[k]['sira_esnek']} | skor biz={O[k]['ilk_skor']:.3f} onlar={T[k]['ilk_skor']:.3f}")
        print(f"      biz  ilk3: {[c[-34:] for c in O[k]['ilk10'][:3]]}")
        print(f"      onlar ilk3: {[c[-34:] for c in T[k]['ilk10'][:3]]}")


if __name__ == "__main__":
    main()
