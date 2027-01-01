"""Hibrit soru seti üretim hattı (LLM + otomatik kontrol + manuel onay). Açıklama: EVAL_SET.md

  python scripts/build_eval_set.py ornekle --run pilot     1) ilaç/parça seçer            -> gorevler.jsonl
  python scripts/build_eval_set.py uret    --run pilot     2) soruları LLM'e yazdırır     -> yanitlar.jsonl
  python scripts/build_eval_set.py kontrol --run pilot     3) otomatik kalite kontrol     -> inceleme.csv, adaylar.jsonl
       (inceleme.csv'yi Excel'de aç: karar = 1 onay / 0 ret; soru, kanıt ve notlar düzeltilebilir)
  python scripts/build_eval_set.py aktar   --run pilot     4) onaylananları dışa verir    -> evalset.jsonl, queries_*.jsonl

2. adımda iki yol var:
  --saglayici dosya   (varsayılan) istemler/paket_XXX.txt yazar; herhangi bir sohbet LLM'ine yapıştırılır,
                      dönen JSON satırları yanitlar.jsonl'a kaydedilir.
  --saglayici claude  Claude API ile kendisi üretir (pip install anthropic + API kimliği gerekir, ÜCRETLİDİR).
Her adım yeniden çalıştırılabilir: yanıtı olan görevler tekrar sorulmaz, inceleme.csv'deki kararlar korunur.
"""
from __future__ import annotations

import argparse, csv, io, json, re, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml

from embbench.chunking import chunk_drugs
from embbench.data import load_drugs
from embbench.evalset import Checker, make_record, sample_tasks, task_prompt, to_query
from embbench.queries import load_queries, save_queries

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["task_id", "status", "question", "reference_answer", "difficulty", "absent_terms", "note"],
    "properties": {
        "task_id": {"type": "string"}, "status": {"type": "string", "enum": ["ok", "skip"]},
        "question": {"type": "string"}, "reference_answer": {"type": "string"},
        "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
        "absent_terms": {"type": "array", "items": {"type": "string"}}, "note": {"type": "string"}}}
# inceleme.csv'de insanın değiştirebildiği sütunlar: karar, question, reference_answer, difficulty, reviewer_notes
CSV_COLS = ["karar", "query_id", "set", "category", "difficulty", "drug_name", "question", "reference_answer",
            "reviewer_notes", "hatalar", "uyarilar", "absent_terms", "esdeger_ilaclar", "llm_notu", "metin", "kardes_metin"]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def write_jsonl(p: Path, rows: list[dict]) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read_answers(p: Path) -> dict[str, dict]:
    """yanitlar.jsonl; elle yapıştırılan ```json çitlerini ve JSON listelerini de kabul eder. Son yanıt geçerlidir."""
    if not p.exists():
        return {}
    text = "\n".join(l for l in p.read_text(encoding="utf-8-sig").splitlines() if not l.strip().startswith("```"))
    out, dec, i = {}, json.JSONDecoder(), 0
    while True:
        m = re.compile(r"[\[{]").search(text, i)
        if not m:
            return out
        try:
            obj, i = dec.raw_decode(text, m.start())
        except json.JSONDecodeError as e:
            line = text.count("\n", 0, m.start()) + 1
            sys.exit(f"{p}: {line}. satır civarında bozuk JSON ({e.msg}). Düzeltip yeniden çalıştır.")
        for r in obj if isinstance(obj, list) else [obj]:
            if "task_id" not in r:
                sys.exit(f"{p}: task_id alanı olmayan yanıt var: {str(r)[:120]}")
            out[r["task_id"]] = r


class Run:
    def __init__(self, a):
        self.cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
        if a.run not in self.cfg["runs"]:
            sys.exit(f"'{a.run}' yok. Tanımlı olanlar: {', '.join(self.cfg['runs'])}")
        self.sets = self.cfg["runs"][a.run]
        self.dir = Path(self.cfg["out_dir"]) / a.run
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tasks_p, self.ans_p = self.dir / "gorevler.jsonl", self.dir / "yanitlar.jsonl"
        self.cand_p, self.csv_p = self.dir / "adaylar.jsonl", self.dir / "inceleme.csv"
        self.system = Path(self.cfg["prompt"]).read_text(encoding="utf-8")

    def corpus(self):
        drugs = load_drugs(self.cfg["clean_json"])
        return drugs, chunk_drugs(drugs, **self.cfg["chunking"])

    def gold(self):
        p = self.cfg.get("existing_gold")
        return load_queries(p) if p else []

    def tasks(self) -> list[dict]:
        t = read_jsonl(self.tasks_p)
        return t or sys.exit("Önce 'ornekle' adımını çalıştır.")


# ------------------------------------------------------------------ 1) ornekle
def cmd_ornekle(a):
    r = Run(a)
    if r.ans_p.exists() and not a.yeniden:
        sys.exit(f"{r.ans_p} zaten var; görevler değişirse yanıtlar boşa gider. Emin isen --yeniden ekle.")
    drugs, chunks = r.corpus()
    tasks = sample_tasks(drugs, chunks, r.sets, r.cfg["seed"], {q.drug_id for q in r.gold() if q.drug_id},
                         r.cfg["max_per_ingredient"], r.cfg["max_per_drug"])
    write_jsonl(r.tasks_p, tasks)
    print(f"{len(tasks)} görev, {len({t['drug_id'] for t in tasks})} farklı ilaç -> {r.tasks_p}")
    for (s, c), n in sorted(Counter((t["set"], t["category"]) for t in tasks).items()):
        print(f"  {s:7s} {c:15s} {n}")


# ------------------------------------------------------------------ 2) uret
def ask_claude(client, model: str, effort: str, system: str, t: dict) -> dict:
    resp = client.beta.messages.create(
        model=model, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": task_prompt(t)}])
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"kullanılabilir yanıt yok: {resp.stop_reason}")
    out = json.loads(next(b.text for b in reversed(resp.content) if b.type == "text"))
    return {**out, "task_id": t["task_id"], "generator": resp.model,
            "usage": {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens}}


def cmd_uret(a):
    r = Run(a)
    done = read_answers(r.ans_p)
    todo = [t for t in r.tasks() if t["task_id"] not in done][: a.limit or None]
    print(f"{len(done)} yanıt hazır, {len(todo)} görev bekliyor")
    d = r.dir / "istemler"
    for old in d.glob("paket_*.txt"):  # yalnızca bu betiğin yazdığı, artık eskimiş paketler
        old.unlink()
    if not todo:
        return
    if a.saglayici == "dosya":
        d.mkdir(exist_ok=True)
        for i in range(0, len(todo), a.paket):
            part = todo[i:i + a.paket]
            body = "\n\n".join(f"=== GÖREV {j + 1}/{len(part)} ===\n{task_prompt(t)}" for j, t in enumerate(part))
            (d / f"paket_{i // a.paket + 1:03d}.txt").write_text(
                f"{r.system}\n\n---\n\nAşağıda {len(part)} bağımsız görev var. Her görev için bir JSON nesnesi yaz; "
                f"her nesne ayrı satırda olsun, başka hiçbir şey yazma.\n\n{body}\n", encoding="utf-8")
        print(f"{-(-len(todo) // a.paket)} paket -> {d}\nYanıtları {r.ans_p} dosyasına ekle, sonra 'kontrol' çalıştır.")
        return
    try:
        import anthropic
    except ImportError:
        sys.exit("anthropic paketi kurulu değil: pip install anthropic")
    client, use, failed = anthropic.Anthropic(), Counter(), 0
    with open(r.ans_p, "a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(a.paralel) as ex:
        futs = {ex.submit(ask_claude, client, a.model, a.effort, r.system, t): t["task_id"] for t in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                out = fu.result()
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError,
                    anthropic.BadRequestError) as e:  # her görevde tekrarlar, devam etmenin anlamı yok
                ex.shutdown(cancel_futures=True)
                sys.exit(f"API isteği reddetti: {e}")
            except (anthropic.APIStatusError, anthropic.APIConnectionError, RuntimeError, ValueError) as e:
                failed += 1
                print(f"  {futs[fu]}: {type(e).__name__}: {e}")
                continue
            use.update(out.pop("usage"))
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}")
    print(f"bitti: {len(todo) - failed} yanıt, {failed} hata; token giriş/çıkış = {use['in']}/{use['out']}. "
          + ("Aynı komutla kalanlar yeniden denenir." if failed else ""))


# ------------------------------------------------------------------ 3) kontrol
def _safe(v) -> str:
    """Excel '-20°C' gibi hücreleri formül sanmasın."""
    s = "" if v is None else str(v)
    return "'" + s if s[:1] in "=+-@" else s


def _unsafe(s: str) -> str:
    s = (s or "").strip()
    return s[1:] if s[:1] == "'" and s[1:2] in "=+-@" else s


def read_review(p: Path) -> dict[str, dict]:
    if not p.exists():
        return {}
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # Excel 'CSV' olarak kaydetmişse Türkçe Windows kodlaması
        text = raw.decode("cp1254")
    head = text.split("\n", 1)[0]
    rows = csv.DictReader(io.StringIO(text, newline=""), delimiter=max(";,\t", key=head.count))
    out = {r["query_id"]: {k: _unsafe(v) for k, v in r.items() if k} for r in rows if r.get("query_id")}
    bad = [q for q, r in out.items() if r["karar"] not in ("", "0", "1")]
    if bad:
        sys.exit(f"karar yalnızca 1, 0 ya da boş olabilir: {', '.join(bad)}")
    return out


def apply_review(rec: dict, row: dict | None) -> str:
    """CSV'deki insan düzeltmelerini kayda işler, kararı döndürür."""
    if not row:
        return ""
    for k in ("question", "reference_answer", "difficulty"):
        new = re.sub(r"\s+", " ", row[k]).strip()
        # Excel'in 'CSV' kaydı Türkçe kod sayfasında olmayan işaretleri (ör. '−') '?' yapar; bu, düzeltme sayılmaz
        if new != rec[k] and new != rec[k].encode("cp1254", "replace").decode("cp1254"):
            rec[k] = new
    rec["reviewer_notes"] = row["reviewer_notes"]
    rec["validation_status"] = ("approved" if row["karar"] == "1" else
                                "human_reviewed" if row["karar"] == "0" or row["reviewer_notes"] else "auto_generated")
    return row["karar"]


def cmd_kontrol(a):
    r = Run(a)
    tasks, ans = {t["task_id"]: t for t in r.tasks()}, read_answers(r.ans_p)
    unknown = set(ans) - set(tasks)
    if unknown:
        print(f"UYARI: görev listesinde olmayan {len(unknown)} yanıt atlandı: {sorted(unknown)[:5]}")
    review, drugs_chunks = read_review(r.csv_p), r.corpus()
    ck = Checker(*drugs_chunks)
    recs, skipped = [], []
    for tid, t in tasks.items():
        if tid not in ans:
            continue
        if ans[tid].get("status") != "ok":
            skipped.append((tid, ans[tid].get("note", "")))
            continue
        rec = make_record(t, ans[tid], ans[tid].get("generator", "elle"))
        rec["ground_truth_chunk_id"] = t["chunk_id"]  # kanıt birden çok parçadaysa görevin parçası tercih edilir
        rec["_karar"] = apply_review(rec, review.get(tid))
        recs.append(ck.check(rec))
    ck.check_duplicates([x for x in recs if x["_karar"] != "0"], [q.text for q in r.gold()])
    # onay bekleyenler üstte: önce altın, sonra uyarılı gümüş
    recs.sort(key=lambda x: (x["_karar"] != "", x["set"] != "golden", not x["qc"]["errors"], not x["qc"]["warnings"]))
    with open(r.csv_p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, CSV_COLS, delimiter=";")
        w.writeheader()
        for x in recs:
            t = tasks[x["query_id"]]
            w.writerow({k: _safe(v) for k, v in {
                "karar": x["_karar"], **{k: x[k] for k in ("query_id", "set", "category", "difficulty", "drug_name",
                                                          "question", "reference_answer", "reviewer_notes")},
                "hatalar": " | ".join(x["qc"]["errors"]), "uyarilar": " | ".join(x["qc"]["warnings"]),
                "absent_terms": ", ".join(x["absent_terms"]),
                "esdeger_ilaclar": ", ".join(ck.drugs[i].drug_name for i in x["equivalent_doc_ids"]),
                "llm_notu": x["generator_note"],
                "metin": "(tüm belge)" if x["is_unanswerable"] else t["text"],
                "kardes_metin": f"{t['sibling']['drug_name']}: {t['sibling']['text']}" if t["sibling"] else ""}.items()})
    write_jsonl(r.cand_p, recs)
    e, u = sum(bool(x["qc"]["errors"]) for x in recs), sum(bool(x["qc"]["warnings"]) and not x["qc"]["errors"] for x in recs)
    print(f"{len(tasks)} görev | {len(recs)} soru | {len(skipped)} atlandı | {len(tasks) - len(recs) - len(skipped)} yanıtsız")
    print(f"kontrol: {len(recs) - e - u} temiz, {u} uyarılı, {e} hatalı -> {r.csv_p}")
    for x in recs:
        for kind in ("errors", "warnings"):
            for m in x["qc"][kind]:
                print(f"  {'HATA ' if kind == 'errors' else 'uyarı'} {x['query_id']}: {m}")
    for tid, why in skipped:
        print(f"  atlandı {tid}: {why}")


# ------------------------------------------------------------------ 4) aktar
def cmd_aktar(a):
    """Kural: hatalı ya da karar=0 olan hiç çıkmaz. Altın yalnızca karar=1 ile çıkar.
    Gümüş temizse onaysız da çıkar; uyarılıysa karar=1 gerekir."""
    if not Path(Run(a).cand_p).exists():
        sys.exit("Önce 'kontrol' adımını çalıştır.")
    cmd_kontrol(a)  # CSV'deki son düzeltmeler denetimden geçsin
    r, out, why = Run(a), [], Counter()
    for x in read_jsonl(r.cand_p):
        k = x.pop("_karar")
        reason = ("reddedildi" if k == "0" else "hatalı" if x["qc"]["errors"] else
                  "altın, onay bekliyor" if x["set"] == "golden" and k != "1" else
                  "uyarılı gümüş, onay bekliyor" if x["qc"]["warnings"] and k != "1" else "")
        if reason:
            why[reason] += 1
        else:
            out.append(x)
    write_jsonl(r.dir / "evalset.jsonl", out)
    for s in ("golden", "silver"):
        save_queries([to_query(x) for x in out if x["set"] == s], r.dir / f"queries_{s}.jsonl")
    print(f"\naktarıldı: {dict(Counter(x['set'] for x in out))} -> {r.dir / 'evalset.jsonl'}")
    print(f"dışarıda kalan: {dict(why)}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("ornekle", cmd_ornekle), ("uret", cmd_uret), ("kontrol", cmd_kontrol), ("aktar", cmd_aktar)):
        p = sub.add_parser(name)
        p.set_defaults(f=fn)
        p.add_argument("--config", default="configs/evalset.yaml")
        p.add_argument("--run", default="pilot")
        if name == "ornekle":
            p.add_argument("--yeniden", action="store_true")
        if name == "uret":
            p.add_argument("--saglayici", choices=["dosya", "claude"], default="dosya")
            p.add_argument("--model", default="claude-opus-5-6")
            p.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
            p.add_argument("--paket", type=int, default=5, help="dosya: bir istemdeki görev sayısı")
            p.add_argument("--paralel", type=int, default=4)
            p.add_argument("--limit", type=int, default=0, help="yalnızca ilk N görev (deneme)")
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
