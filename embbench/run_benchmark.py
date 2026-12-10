"""Kullanım:  python run_benchmark.py --config configs/bench.yaml [--models bge-m3,tfidf-char-baseline]"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse as sp

from embbench.chunking import chunk_drugs
from embbench.data import load_drugs, load_friend_chunks, subset_by_element
from embbench.metrics import abstention_stats, aggregate, per_query_metrics
from embbench.models import EmbOut, build_model
from embbench.queries import fold, generate_tier0, generate_tier2_multi, load_queries, relevant_sets, save_queries
from embbench.retrieval import available_modes, search

HEADLINE = ["hit@1", "hit@5", "hit@5_len", "mrr@10", "mrr@10_len", "ndcg@10", "wrong_drug_top1",
            "unrelated_drug_top1", "wrong_section_top1", "noise_chars@5", "cover_all@5", "cover_any@5"]
SLICE_COLS = ["tier", "section", "variant", "tip", "kardes_var", "doz_ozgu", "ocr_suspect"]


def _key(model_cfg: dict, kind: str, texts: list[str]) -> str:
    h = hashlib.md5(json.dumps(model_cfg, sort_keys=True).encode())
    h.update(kind.encode())
    for t in texts:
        h.update(t.encode())
    return h.hexdigest()[:16]


def encode_cached(emb, mcfg: dict, texts: list[str], kind: str, cache_dir: Path) -> tuple[EmbOut, float]:
    """(embedding, saniye). Cache isabetinde süre 0 döner."""
    if mcfg["kind"] == "tfidf":  # ucuz ve stateful: cache'leme
        t0 = time.time(); o = emb.encode(texts, kind); return o, time.time() - t0
    cache_dir.mkdir(parents=True, exist_ok=True)
    base = cache_dir / f"{mcfg['name']}_{_key(mcfg, kind, texts)}"
    if base.with_suffix(".dense.npy").exists() or base.with_suffix(".sparse.npz").exists():
        d = np.load(base.with_suffix(".dense.npy")) if base.with_suffix(".dense.npy").exists() else None
        s = sp.load_npz(base.with_suffix(".sparse.npz")) if base.with_suffix(".sparse.npz").exists() else None
        return EmbOut(d, s), 0.0
    t0 = time.time()
    o = emb.encode(texts, kind)
    dt = time.time() - t0
    if o.dense is not None:
        np.save(base.with_suffix(".dense.npy"), o.dense)
    if o.sparse is not None:
        sp.save_npz(base.with_suffix(".sparse.npz"), o.sparse)
    return o, dt


def build_corpus(dv: dict, cfg: dict, must: set):
    if "chunks_jsonl" in dv:  # arkadaşın üretim chunking'i
        drugs, chunks = load_friend_chunks(dv["chunks_jsonl"], dv["drugs_jsonl"])
    else:
        drugs = load_drugs(dv["clean_json"], dv.get("metadata_json"))
        if dv.get("subset_drugs"):  # etken madde gruplarını bölmeden alt küme; soru setindeki ilaçlar hep dahil
            drugs = subset_by_element(drugs, dv["subset_drugs"], seed=cfg["queries"]["tier0_seed"], must_include=must)
        chunks = chunk_drugs(drugs, **cfg["chunking"])
    by_drug = defaultdict(list)
    for c in chunks:
        by_drug[c.drug_id].append(c)
    return drugs, chunks, by_drug


def usable(q, ids: set, drugs) -> tuple[bool, str]:
    """Soru bu veri versiyonunda değerlendirilebilir mi?"""
    if q.drug_id is not None and q.drug_id not in ids:
        return False, "ilaç korpusta yok"
    if q.targets and any(t["drug_id"] not in ids for t in q.targets):
        return False, "hedef ilaç korpusta yok"
    if q.absent_terms:  # korpusa bağlı cevapsız soru: terim artık korpusta varsa cevapsız sayılamaz
        hay = [fold(d.drug_name) + " " + fold(d.element) for d in drugs]
        if any(any(fold(t) in h for h in hay) for t in q.absent_terms):
            return False, "korpus-bağımlı cevapsız soru: terim korpusta mevcut"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bench.yaml")
    ap.add_argument("--models", default="", help="virgülle ayrılmış model adları (boş = hepsi)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg["cache_dir"])
    K = cfg.get("top_k", 10)
    qcfg = cfg["queries"]

    # --- önce elle yazılmış sorular (alt küme seçiminde bu ilaçlar zorunlu dahil) ---
    extra = [q for f in qcfg.get("extra_files", []) for q in load_queries(f)]
    must = {q.drug_id for q in extra if q.drug_id} | {d for q in extra for d in q.equivalent_drug_ids}

    versions = {}
    for dv in cfg["data"]:
        drugs, chunks, by_drug = build_corpus(dv, cfg, must)
        versions[dv["name"]] = (drugs, chunks, by_drug)
        print(f"[data] {dv['name']}: {len(drugs)} ilaç, {len(chunks)} chunk (~{len(chunks)/max(1,len(drugs)):.1f}/ilaç)")

    # --- sorular: otomatik tier'lar ilk versiyondan üretilir, tüm versiyonlarda aynı kullanılır ---
    first = next(iter(versions.values()))[0]
    queries = generate_tier0(first, qcfg["tier0_seed"], qcfg["tier0_per_drug_per_section"])
    if qcfg.get("tier2_multi"):
        queries += generate_tier2_multi(first, qcfg["tier2_multi"], qcfg["tier0_seed"])
    queries += extra
    save_queries(queries, out_dir / "queries_used.jsonl")
    cnt = defaultdict(int)
    for q in queries:
        cnt[f"tier{q.tier}" + ("" if q.answerable else "-cevapsiz")] += 1
    print("[queries]", dict(cnt))

    wanted = set(filter(None, args.models.split(",")))
    per_query_rows, summary_rows, slice_rows = [], [], []

    for mcfg in cfg["models"]:
        if wanted and mcfg["name"] not in wanted:
            continue
        print(f"\n=== {mcfg['name']} ===")
        for vname, (drugs, chunks, by_drug) in versions.items():
            ids = {d.drug_id for d in drugs}
            qs, skipped = [], defaultdict(int)
            for q in queries:
                ok, why = usable(q, ids, drugs)
                if ok:
                    qs.append(q)
                else:
                    skipped[why] += 1
            if skipped:
                print(f"  [{vname}] atlanan sorular: {dict(skipped)}")
            emb = build_model(mcfg)  # tfidf için her versiyonda yeniden fit
            C, t_c = encode_cached(emb, mcfg, [c.embed_text for c in chunks], "passage", cache_dir)
            Q, _ = encode_cached(emb, mcfg, [q.text for q in qs], "query", cache_dir)
            dim = C.dense.shape[1] if C.dense is not None else 0
            tput = len(chunks) / t_c if t_c else float("nan")

            rels, keep = {}, []
            for i, q in enumerate(qs):
                if not q.answerable:
                    keep.append(i); continue
                r = relevant_sets(q, by_drug)
                ok = all(r["targets"]) if "targets" in r else bool(r["strict"])
                if ok:
                    rels[q.qid] = r; keep.append(i)
                else:
                    print(f"  UYARI: {q.qid} için ilgili chunk bulunamadı (kanıt/bölüm eşleşmedi), atlandı")

            for mode in available_modes(C):
                top, scores = search(
                    EmbOut(Q.dense[keep] if Q.dense is not None else None,
                           Q.sparse[keep] if Q.sparse is not None else None), C, mode, k=K)
                rows, ans_sc, unans_sc, unans_named_sc = [], [], [], []
                for row_i, qi in enumerate(keep):
                    q = qs[qi]
                    ranked = [chunks[j] for j in top[row_i]]
                    base = dict(qid=q.qid, tier=q.tier, section=q.section or "", model=mcfg["name"], mode=mode,
                                data=vname, answerable=q.answerable, top1_score=float(scores[row_i, 0]),
                                top1_chunk=ranked[0].chunk_id, top1_drug=ranked[0].drug_id,
                                **{k: v for k, v in q.meta.items() if k in SLICE_COLS})
                    if q.answerable:
                        base.update(per_query_metrics(q, ranked, rels[q.qid]))
                        if q.tier == 1:
                            ans_sc.append(base["top1_score"])
                    elif q.tier == 1:
                        (unans_named_sc if q.drug_id else unans_sc).append(base["top1_score"])
                    rows.append(base)
                per_query_rows += rows
                eval_rows = [r for r in rows if r["answerable"]]
                abst = abstention_stats(ans_sc, unans_sc + unans_named_sc)
                abst_named = abstention_stats(ans_sc, unans_named_sc)
                for t in sorted({r["tier"] for r in eval_rows}):  # tier'lar KARIŞTIRILMADAN raporlanır
                    tr = [r for r in eval_rows if r["tier"] == t]
                    extra_cols = {}
                    if t == 1:
                        extra_cols = {**abst, "abst_auroc_named": abst_named["abst_auroc"],
                                      "n_unans": len(unans_sc) + len(unans_named_sc)}
                    summary_rows.append({"data": vname, "model": mcfg["name"], "mode": mode, "tier": t,
                                         "n_q": len(tr), "dim": dim, "chunks_per_s": tput,
                                         **aggregate(tr), **extra_cols})
                df = pd.DataFrame(eval_rows)
                for col in SLICE_COLS:
                    if col not in df:
                        continue
                    for val, g in df.groupby(col, dropna=True):
                        if val in ("", None):
                            continue
                        slice_rows.append({"data": vname, "model": mcfg["name"], "mode": mode,
                                           "slice": f"{col}={val}", "n_q": len(g),
                                           **{k: float(g[k].mean()) for k in HEADLINE if k in g}})
                a = next((r for r in reversed(summary_rows) if r["tier"] == 1 and r["mode"] == mode
                          and r["model"] == mcfg["name"] and r["data"] == vname), {"abst_auroc": float("nan")})
                g1 = df[df.tier == 1] if "tier" in df else df
                print(f"  [{vname}/{mode}] altın(T1) hit@1={g1['hit@1'].mean():.3f} hit@5={g1['hit@5'].mean():.3f} "
                      f"mrr={g1['mrr@10'].mean():.3f} unrelated_top1={g1['unrelated_drug_top1'].mean():.3f} "
                      f"| abst_auroc={a['abst_auroc']:.2f}" if len(g1) else f"  [{vname}/{mode}] (T1 yok)")
            del emb, C, Q
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    pd.DataFrame(per_query_rows).to_json(out_dir / "per_query.jsonl", orient="records", lines=True, force_ascii=False)
    S = pd.DataFrame(summary_rows)
    S.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(slice_rows).to_csv(out_dir / "slices.csv", index=False)
    names = {0: "Tier 0 - şablon (ilaç+bölüm)", 1: "Tier 1 - ALTIN (elle yazılmış)",
             2: "Tier 2 - çoklu ilaç", 3: "Tier 3 - LLM + onay"}
    cols = ["data", "model", "mode", "n_q", "dim"] + [c for c in HEADLINE if c in S] + \
           [c for c in ("abst_auroc", "abst_auroc_named", "abst_reject@ans90") if c in S]
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        for t, g in S.groupby("tier"):
            f.write(f"### {names.get(t, t)}\n\n")
            f.write(g[cols].dropna(axis=1, how="all").round(3).to_markdown(index=False) + "\n\n")
    print(f"\nSonuçlar: {out_dir}/summary.md, summary.csv, slices.csv, per_query.jsonl, queries_used.jsonl")


if __name__ == "__main__":
    main()
