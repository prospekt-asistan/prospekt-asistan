"""Tier 3 (gümüş): chunk'lardan hasta sorusu üret, elle doğrula.

  1) python scripts/gen_llm_questions.py gen --config configs/bench.yaml --n 150 --provider anthropic --model <model-adı>
     -> results/tier1_candidates.csv  (approved sütunu boş)
  2) CSV'yi aç, approved sütununa 1 (iyi) / 0 (kötü) yaz; gerekirse question'ı düzelt.
  3) python scripts/gen_llm_questions.py export
     -> results/queries_tier3_reviewed.jsonl  (bench.yaml > queries.extra_files'a ekle)

Sağlayıcılar: anthropic (ANTHROPIC_API_KEY), openai (OpenAI uyumlu uç nokta: Ollama/vLLM; OPENAI_BASE_URL, OPENAI_API_KEY),
stub (test).  Otomatik kontrol: evidence chunk metninde birebir geçmeli, soru marka adını içermeli.
"""
from __future__ import annotations

import argparse, csv, json, os, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from embbench.chunking import chunk_drugs
from embbench.data import load_drugs
from embbench.queries import Query, _short_name, save_queries

PROMPT = """Aşağıda "{drug}" ilacının kullanma talimatından bir bölüm var.
Bir HASTA'nın bu ilaç hakkında sorabileceği, cevabı YALNIZCA bu metinde bulunan tek bir soru yaz.
Kurallar:
- Soru günlük dilde olsun ve "{brand}" adını içersin.
- Soruda metindeki cümleleri kopyalama; kendi kelimelerinle sor.
- Cevabın geçtiği cümleyi metinden BİREBİR kopyala (evidence).
- Metinde somut bir bilgi (doz, süre, sıcaklık, yan etki, kimler kullanmamalı vb.) yoksa SKIP yaz.
Yanıtı yalnızca JSON ver: {{"question": "...", "evidence": "..."}}  veya  SKIP

METİN:
{text}"""


def ask(provider: str, model: str, prompt: str) -> str:
    if provider == "stub":
        lines = prompt.split("METİN:\n")[1].split("\n")
        brand = re.search(r'"([^"]+)" adını', prompt).group(1)
        return json.dumps({"question": f"{brand} ile ilgili bir şey soracağım?", "evidence": lines[min(1, len(lines) - 1)]})
    if provider == "anthropic":
        import anthropic
        r = anthropic.Anthropic().messages.create(model=model, max_tokens=400,
                                                  messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    if provider == "openai":
        import requests
        base = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
        r = requests.post(f"{base}/chat/completions", timeout=120,
                          headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY','x')}"},
                          json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3})
        return r.json()["choices"][0]["message"]["content"]
    raise ValueError(provider)


def gen(a):
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    dv = cfg["data"][0]
    drugs = {d.drug_id: d for d in load_drugs(dv["clean_json"], dv.get("metadata_json"))}
    chunks = [c for c in chunk_drugs(list(drugs.values()), **cfg["chunking"])
              if c.section != "header" and len(c.text) >= 300]
    random.Random(a.seed).shuffle(chunks)
    rows, tried = [], 0
    for c in chunks:
        if len(rows) >= a.n:
            break
        tried += 1
        d = drugs[c.drug_id]; brand = _short_name(d)
        raw = ask(a.provider, a.model, PROMPT.format(drug=d.drug_name, brand=brand, text=c.text))
        if "SKIP" in raw[:10]:
            continue
        try:
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            q, ev = j["question"].strip(), j["evidence"].strip()
        except Exception:
            continue
        if ev not in c.text or brand.lower() not in q.lower():
            continue  # evidence birebir değil ya da soru ilaç adını içermiyor
        rows.append({"qid": f"t1-{c.chunk_id}", "drug_id": c.drug_id, "drug": d.drug_name,
                     "section": c.section, "question": q, "evidence": ev, "approved": ""})
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} aday soru ({tried} chunk denendi) -> {out}")


def export(a):
    qs = []
    for r in csv.DictReader(open(a.out, encoding="utf-8-sig")):
        if r["approved"].strip() == "1":
            qs.append(Query(qid=r["qid"], text=r["question"], tier=3, drug_id=r["drug_id"],
                            section=r["section"], evidence=r["evidence"]))
    save_queries(qs, a.jsonl)
    print(f"{len(qs)} onaylı soru -> {a.jsonl}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--config", default="configs/bench.yaml")
    g.add_argument("--n", type=int, default=150); g.add_argument("--seed", type=int, default=7)
    g.add_argument("--provider", default="anthropic"); g.add_argument("--model", default="")
    g.add_argument("--out", default="results/tier1_candidates.csv"); g.set_defaults(f=gen)
    e = sub.add_parser("export"); e.add_argument("--out", default="results/tier1_candidates.csv")
    e.add_argument("--jsonl", default="results/queries_tier3_reviewed.jsonl"); e.set_defaults(f=export)
    a = ap.parse_args(); a.f(a)
