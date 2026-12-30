"""Modelleri güven aralığıyla karşılaştıran rapor.

  python scripts/compare_report.py --run results/kt_v1 --tier 1 --ref "bge-m3/dense"

Her yapılandırma (model/mod [veri]) için ortalama ve %95 bootstrap güven aralığı verir. Referansa göre FARK da
eşleştirilmiş (aynı sorular üzerinde) bootstrap ile hesaplanır; aralık 0'ı içermiyorsa fark "anlamlı" sayılır.
58 soruda 2-3 soruluk farklar genelde anlamlı çıkmaz; bu rapor tam olarak onu göstermek içindir.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["hit@1", "hit@5", "mrr@10", "ndcg@10", "unrelated_drug_top1", "cover_all@5"]
LOWER_IS_BETTER = {"unrelated_drug_top1", "wrong_drug_top1", "noise_chars@5"}


def build_matrix(p: pd.DataFrame, metric: str, multi_data: bool):
    """satır: yapılandırma, sütun: qid (yalnızca TÜM yapılandırmalarda ortak olan sorular)."""
    p = p.copy()
    p["cfg"] = p["model"] + "/" + p["mode"] + ((" [" + p["data"] + "]") if multi_data else "")
    pv = p.pivot_table(index="cfg", columns="qid", values=metric, aggfunc="mean")
    return pv.dropna(axis=1, how="any")


def boot(M: np.ndarray, ref_i: int | None, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    n = M.shape[1]
    idx = rng.integers(0, n, size=(n_boot, n))
    means = M[:, idx].mean(axis=2)  # [cfg, boot]
    ci = np.percentile(means, [2.5, 97.5], axis=1).T
    diff_ci = None
    if ref_i is not None:
        d = means - means[ref_i]
        diff_ci = np.percentile(d, [2.5, 97.5], axis=1).T
    return M.mean(axis=1), ci, diff_ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<run_name> klasörü")
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--ref", default="", help="referans yapılandırma, örn. 'bge-m3/dense' (boş = ilk)")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    run = Path(a.run)
    p = pd.read_json(run / "per_query.jsonl", lines=True)
    p = p[(p.tier == a.tier) & (p.answerable)]
    if p.empty:
        sys.exit("Bu tier için cevaplanabilir soru yok.")
    multi_data = p["data"].nunique() > 1
    metrics = [m for m in METRICS if m in p and p[m].notna().any()]
    out = [f"# Model karşılaştırması: Tier {a.tier}\n"]
    csv_rows = []
    for m in metrics:
        M = build_matrix(p, m, multi_data)
        cfgs = list(M.index)
        ref = a.ref if a.ref in cfgs else cfgs[0]
        mean, ci, dci = boot(M.values, cfgs.index(ref), a.n_boot, a.seed)
        lower = m in LOWER_IS_BETTER
        out.append(f"## {m}  (n={M.shape[1]} soru, referans: {ref}, {'düşük' if lower else 'yüksek'} iyi)\n")
        out.append("| yapılandırma | ortalama | %95 aralık | referansa fark | fark %95 aralık | anlamlı mı |")
        out.append("|:--|--:|:--:|--:|:--:|:--:|")
        for i in np.argsort(mean if lower else -mean):
            c = cfgs[i]
            if c == ref:
                diff, dr, sig = "-", "-", "(referans)"
            else:
                d = mean[i] - mean[cfgs.index(ref)]
                sig_ = dci[i][0] > 0 or dci[i][1] < 0
                better = (d < 0) if lower else (d > 0)
                diff, dr = f"{d:+.3f}", f"[{dci[i][0]:+.3f}, {dci[i][1]:+.3f}]"
                sig = ("evet, daha iyi" if better else "evet, daha kötü") if sig_ else "hayır"
            out.append(f"| {c} | {mean[i]:.3f} | [{ci[i][0]:.3f}, {ci[i][1]:.3f}] | {diff} | {dr} | {sig} |")
            csv_rows.append({"metric": m, "config": c, "mean": mean[i], "ci_lo": ci[i][0], "ci_hi": ci[i][1], "n": M.shape[1]})
        out.append("")
    (run / f"compare_tier{a.tier}.md").write_text("\n".join(out), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(run / f"compare_tier{a.tier}.csv", index=False)
    print("\n".join(out))
    print(f"-> {run}/compare_tier{a.tier}.md")


if __name__ == "__main__":
    main()
